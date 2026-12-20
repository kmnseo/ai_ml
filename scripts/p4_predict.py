from pathlib import Path
import json
import sys

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

# 학습 때와 똑같은 전처리와 모델을 가져온다
from p2_create_dataset import load_raw_keypoints, create_sequences, STRIDE, SEQ_LENGTH, TARGET_FPS
from p3_train_mlp import ActionCNN

MODEL_PATH = ROOT / "checkpoints" / "final_cnn.pth"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"
TEST_DIR = ROOT / "data" / "test_keypoints"          # p1 --split test의 결과
VIDEO_DIR = ROOT / "data" / "raw_videos" / "test"
OUTPUT_DIR = ROOT / "data" / "output"

BONES = [(11, 12), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28),
         (11, 13), (13, 15), (12, 14), (14, 16)]
GREEN, RED, WHITE = (80, 200, 80), (60, 60, 235), (255, 255, 255)   # BGR


def draw_video(video_path, npz_path, probs, names, true_name, out_path):
    """관절, 구간별 예측, 확신도를 원본 영상 위에 그린다"""
    points = np.load(npz_path, allow_pickle=True)["image_landmarks"]
    by_frame = {int(f): points[points[:, 0] == f][:, 2:4] for f in np.unique(points[:, 0])}
    first = min(by_frame)                             # 사람이 처음 잡힌 프레임

    cap = cv2.VideoCapture(str(video_path))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    s = min(w, h) / 720                               # 화면 크기에 맞춘 글자 배율
    t = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 이 프레임이 가운데에 가장 가까운 창의 예측을 보여 준다
        k = round(((t - first) * TARGET_FPS / fps - SEQ_LENGTH / 2) / STRIDE)
        prob = probs[min(max(k, 0), len(probs) - 1)]
        pred = names[prob.argmax()]
        color = GREEN if pred == true_name else RED   # 틀린 순간은 빨간색

        if t in by_frame:
            q = by_frame[t].astype(int)
            for a, b in BONES:
                cv2.line(frame, tuple(map(int, q[a])), tuple(map(int, q[b])), color, max(2, int(4 * s)), cv2.LINE_AA)

        cv2.rectangle(frame, (0, 0), (w, int(92 * s)), (30, 30, 30), -1)
        cv2.putText(frame, f"Pred: {pred}  {prob.max():.0%}", (int(16 * s), int(40 * s)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1 * s, color, max(1, int(3 * s)), cv2.LINE_AA)
        cv2.putText(frame, f"True: {true_name}", (int(16 * s), int(78 * s)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9 * s, WHITE, max(1, int(2 * s)), cv2.LINE_AA)
        writer.write(frame)
        t += 1

    cap.release()
    writer.release()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)
    names = sorted(labels, key=labels.get)

    model = ActionCNN(num_classes=len(names)).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()

    paths = [p for p in sorted(TEST_DIR.glob("*/*.npz")) if p.parent.name in labels]
    if not paths:
        raise RuntimeError(f"테스트 키포인트가 없습니다: {TEST_DIR}/<클래스>/*.npz")

    rows = []
    cm = np.zeros((len(names), len(names)), dtype=int)

    for path in paths:
        true_name = path.parent.name
        sequences = create_sequences(load_raw_keypoints(path))
        if not sequences:
            print(f"건너뜀 (30프레임보다 짧음): {path.name}")
            continue

        with torch.no_grad():
            X = torch.from_numpy(np.asarray(sequences)).to(device)
            probs = torch.softmax(model(X), dim=1).cpu().numpy()      # (창 수, 4)

        # 영상 하나의 답은 모든 창의 확률 평균으로 정한다
        mean = probs.mean(axis=0)
        pred = names[mean.argmax()]
        cm[labels[true_name], labels[pred]] += 1
        rows.append({"video": path.stem, "true": true_name, "pred": pred,
                     "confidence": round(float(mean.max()), 3), "correct": pred == true_name,
                     "windows": len(probs),
                     "window_acc": round(float((probs.argmax(axis=1) == labels[true_name]).mean()), 3)})

        video_path = VIDEO_DIR / true_name / f"{path.stem}.mp4"
        if video_path.exists():       # 영상이 없어도 예측은 할 수 있다
            draw_video(video_path, path, probs, names, true_name,
                       OUTPUT_DIR / f"{true_name}_{path.stem}.mp4")

    if not rows:
        raise RuntimeError("예측할 수 있는 영상이 없습니다.")

    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT_DIR / "test_results.csv", index=False, encoding="utf-8-sig")
    print(f"\n{result.to_string(index=False)}")
    print(f"\nTest accuracy: {result['correct'].sum()}/{len(result)} = {result['correct'].mean():.1%}")

    print("\nConfusion matrix (videos, rows = true, cols = predicted)")
    print(" " * 14 + "".join(f"{n[:12]:>14}" for n in names))
    for i, name in enumerate(names):
        print(f"{name[:12]:>14}" + "".join(f"{v:>14}" for v in cm[i]))
    print(f"\nSaved: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()