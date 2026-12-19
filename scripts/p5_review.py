from pathlib import Path
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from p2_create_dataset import (INPUT_DIR, SEQ_LENGTH, STRIDE, angle_features,
                               create_sequences, load_raw_keypoints, person_id)
from p3_train_mlp import (ActionCNN, ActionMLP, BATCH_SIZE, EPOCHS,
                          LEARNING_RATE, make_folds)
from utils.viser_test import PoseViser, POSE_CONNECTIONS

VIDEO_DIR = ROOT / "data" / "raw_videos" / "train"
OUTPUT_DIR = ROOT / "data" / "output"
NAMES = ["correct", "forward_lean", "shallow", "valgus"]
VAL_PEOPLE = {"P01", "Y01", "Y08", "Y09"}       # p2와 같은 순서로 창을 만들기 위해 필요
SEEDS = (42, 43, 44)

# 영상을 보고 직접 분류한 촬영 방향 (여기에 없으면 측면)
FRONT = {"P01", "P05", "P16", "Y01", "Y02", "Y04", "Y06", "Y12", "Y15", "Y22",
         "Y24", "Y25", "Y33", "Y34", "Y38", "P07", "P13", "P15", "P18", "P19"}
DIAGONAL = {"X01", "X02", "X03", "X04", "Y10", "Y14", "Y17", "Y18", "Y20", "Y27", "Y32", "Y37"}


def view_of(person):
    return "front" if person in FRONT else "diagonal" if person in DIAGONAL else "side"


def load_clips():
    """모든 학습 클립을 p2와 같은 순서(학습 → 검증)로 읽는다"""
    paths = [p for name in NAMES for p in sorted((INPUT_DIR / name).glob("*.npz"))]
    paths.sort(key=lambda p: person_id(p) in VAL_PEOPLE)
    clips = []
    for path in paths:
        motion = load_raw_keypoints(path)
        image = np.load(path, allow_pickle=True)["image_landmarks"]
        clips.append({"path": path, "name": path.stem, "label": path.parent.name,
                      "person": person_id(path), "motion": load_raw_keypoints(path, None), "image": image,
                      "angle": create_sequences(motion),
                      "coord": [motion[s:s + SEQ_LENGTH].reshape(SEQ_LENGTH, 99)
                                for s in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE)]})
    return clips


def cross_validate(clips, kind, model_class):
    """p3의 교차 검증과 같은 방법. 창마다 어떤 답을 냈는지 돌려준다"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X = np.asarray([w for c in clips for w in c[kind]], dtype=np.float32)
    y = np.asarray([NAMES.index(c["label"]) for c in clips for _ in c[kind]], dtype=np.int64)
    people = np.asarray([c["person"] for c in clips for _ in c[kind]])
    preds = np.zeros((len(SEEDS), len(y)), dtype=int)

    for i, seed in enumerate(SEEDS):
        folds = make_folds(y, people, 5, seed)
        for k in range(5):
            train = folds != k
            torch.manual_seed(seed)
            model = model_class(X.shape[1] * X.shape[2], len(NAMES)).to(device)
            counts = np.bincount(y[train], minlength=len(NAMES))
            weights = counts.sum() / (len(NAMES) * counts)
            criterion = nn.CrossEntropyLoss(
                weight=torch.tensor(weights, dtype=torch.float32).to(device))
            optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
            loader = DataLoader(TensorDataset(torch.tensor(X[train]), torch.tensor(y[train])),
                                batch_size=BATCH_SIZE, shuffle=True)
            model.train()
            for _ in range(EPOCHS):
                for xb, yb in loader:
                    xb, yb = xb.to(device), yb.to(device)
                    optimizer.zero_grad()
                    criterion(model(xb), yb).backward()
                    optimizer.step()
            model.eval()
            with torch.no_grad():
                preds[i, ~train] = model(torch.tensor(X[~train]).to(device)).argmax(1).cpu().numpy()

    return preds, (preds == y).mean()


def bottom_values(clip):
    """가장 깊이 앉은 프레임과 그때의 자세 값"""
    image = clip["image"]
    frames = np.unique(image[:, 0]).astype(int)
    points = np.stack([image[image[:, 0] == f][:, 2:4] for f in frames])
    b = int(points[:, [23, 24], 1].mean(1).argmax())          # 화면에서 골반이 가장 낮은 순간
    p = points[b]
    f = angle_features(clip["motion"])[frames[b] - frames[0]]
    ratio = abs(p[25, 0] - p[26, 0]) / (abs(p[27, 0] - p[28, 0]) + 1e-6)
    return {"frame": int(frames[b]),
            "thigh_above": round(90 - (f[1] + f[4]) / 2 * 180, 1),   # 허벅지가 수평보다 위인 각도
            "lean": round(float(f[7] * 180), 1),                      # 상체 - 정강이
            "knee_ankle_2d": round(float(ratio), 2)}                  # 정면에서만 의미 있음


def analyze(clips):
    print("교차 검증 중...")
    _, acc_base = cross_validate(clips, "coord", ActionMLP)
    _, acc_mlp = cross_validate(clips, "angle", ActionMLP)
    preds, acc_cnn = cross_validate(clips, "angle", ActionCNN)
    print(f"\nMLP + 좌표: {acc_base:.2%} | MLP + 각도: {acc_mlp:.2%} | 1D-CNN + 각도: {acc_cnn:.2%}")

    rows, start = [], 0
    for clip in clips:
        n = len(clip["angle"])
        count = np.bincount(preds[:, start:start + n].ravel(), minlength=len(NAMES))
        start += n
        rows.append({"clip": clip["name"], "label": clip["label"], "view": view_of(clip["person"]),
                     "right": int(count[NAMES.index(clip["label"])]), "total": int(count.sum()),
                     **dict(zip(NAMES, count.tolist())), **bottom_values(clip)})
    table = pd.DataFrame(rows)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT_DIR / "cv_clips.csv", index=False, encoding="utf-8-sig")

    by_view = table.groupby("view")[["right", "total"]].sum()
    by_view["accuracy"] = (by_view["right"] / by_view["total"]).map("{:.1%}".format)
    by_view["clips"] = table.groupby("view").size()
    print("\n촬영 방향별 정확도\n" + by_view.to_string())

    both = table.groupby(["label", "view"])[["right", "total"]].sum()
    print("\n클래스 x 촬영 방향\n" + (both["right"] / both["total"]).map("{:.0%}".format).unstack(fill_value="-").to_string())

    table["accuracy"] = table["right"] / table["total"]
    table = table.sort_values("accuracy", kind="stable").reset_index(drop=True)
    print("\n많이 틀린 클립 10개\n" + table.head(10).drop(columns=["accuracy"]).to_string(index=False))
    return table


def read_video(clip):
    """영상을 읽고 그 위에 2D 관절을 그린다"""
    image = clip["image"]
    points = {int(f): image[image[:, 0] == f][:, 2:4] for f in np.unique(image[:, 0])}
    # 사람이 크게 보이도록, 관절이 움직인 범위 주변만 남긴다
    xy = image[:, 2:4]
    margin = 0.2 * np.ptp(xy[:, 1])
    x0, y0 = np.maximum(xy.min(0) - margin, 0).astype(int)
    x1, y1 = (xy.max(0) + margin).astype(int)

    cap = cv2.VideoCapture(str(VIDEO_DIR / clip["label"] / f"{clip['name']}.mp4"))
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if len(frames) in points:
            q = points[len(frames)].astype(int)
            width = max(2, min(frame.shape[:2]) // 180)
            for a, b in POSE_CONNECTIONS:
                cv2.line(frame, tuple(map(int, q[a])), tuple(map(int, q[b])), (0, 200, 255), width, cv2.LINE_AA)
        frame = frame[y0:y1, x0:x1]
        scale = 480 / frame.shape[0]
        frame = cv2.resize(frame, (int(frame.shape[1] * scale), 480))
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def show(clips, table):
    """왼쪽은 3D 관절, 오른쪽 패널은 원본 영상과 예측 결과"""
    vis = PoseViser(fps=30)
    server = vis.server
    server.scene.set_up_direction("+y")
    server.gui.configure_theme(control_width="large")
    by_name = {c["name"]: c for c in clips}

    options = [f"{r.clip} ({r.label}) {r.right}/{r.total}" for r in table.itertuples()]
    choice = server.gui.add_dropdown("클립 (많이 틀린 순서)", options)
    play = server.gui.add_checkbox("재생", False)
    info = server.gui.add_markdown("")
    picture = server.gui.add_image(np.zeros((480, 360, 3), dtype=np.uint8), format="jpeg")
    slider = server.gui.add_slider("프레임", 0, 1000, 1, 0)

    @server.on_client_connect
    def _(client):
        client.camera.position = (0.0, 1.0, -2.2)
        client.camera.look_at = (0.0, 0.7, 0.0)

    print(f"\n브라우저에서 열기: http://localhost:{server.get_port()}   (끝내기: Ctrl+C)")
    current, shown = None, None

    while True:
        if choice.value != current:                     # 다른 클립을 고르면 새로 읽는다
            current = choice.value
            row = table.iloc[options.index(current)]
            clip = by_name[row["clip"]]
            frames = read_video(clip)
            first = int(clip["image"][:, 0].min())
            motion = clip["motion"].copy()
            ankle = motion[:, [27, 28]].mean(axis=1, keepdims=True)      # 프레임마다 양 발목의 가운데
            motion[:, :, [0, 2]] -= ankle[:, :, [0, 2]]                  # 발의 앞뒤·좌우 위치를 고정한다
            motion[:, :, 1] -= motion[:, 27:33, 1].min(axis=1, keepdims=True)   # 프레임마다 발을 바닥에 맞춘다
            motion[:, :, 0] *= -1                          # 영상과 좌우 방향을 맞춘다
            slider.max = len(frames) - 1
            slider.value = int(row["frame"])                # 가장 깊이 앉은 순간부터 보여 준다
            answers = ", ".join(f"{n} {row[n]}" for n in NAMES if row[n])
            info.content = (f"**정답: {row['label']}** ({row['view']})  \n"
                            f"**예측: {answers}** (창 {row['total']}번 중 {row['right']}번 정답)  \n"
                            f"최저점 {row['frame']}프레임: 허벅지 수평 위 {row['thigh_above']}°, "
                            f"상체-정강이 {row['lean']}°, 무릎/발목 비 {row['knee_ankle_2d']}")
            shown = None

        t = min(slider.value, len(frames) - 1)
        if t != shown:
            vis._update_frame(motion[min(max(t - first, 0), len(motion) - 1)])
            picture.image = frames[t]
            shown = t
        if play.value:
            slider.value = (t + 1) % len(frames)
        time.sleep(1 / 30)


if __name__ == "__main__":
    clips = load_clips()
    table = analyze(clips)
    show(clips, table)
