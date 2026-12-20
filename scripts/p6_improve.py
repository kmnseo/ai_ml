"""
테스트(8/19)에서 찾은 문제를 개선하는 실험
  실험 11: 정면에서 무릎이 벌어져 있어도 무릎 모임으로 답함 -> 화면(2D) 무릎 간격을 특징으로 추가
  실험 12: 오류가 두 개여도 하나만 답함 -> 오류마다 있다/없다를 따로 답하는 다중 라벨 모델
채택은 테스트 점수가 아니라 교차 검증으로 정한다.
"""
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from p2_create_dataset import (INPUT_DIR, SEQ_LENGTH, STRIDE, TARGET_FPS,
                               angle_features, load_raw_keypoints, person_id)
from p3_train_mlp import ActionCNN, ActionMLP, BATCH_SIZE, EPOCHS, LEARNING_RATE, make_folds

TEST_DIR = ROOT / "data" / "test_keypoints"
MULTI_DIR = ROOT / "data" / "multi_keypoints"          # 복합 오류 키포인트 (train, test)
VIDEO_DIR = ROOT / "data" / "raw_videos"
MODEL_DIR = ROOT / "checkpoints"

NAMES = ["correct", "forward_lean", "shallow", "valgus"]
ERRORS = NAMES[1:]                                     # 다중 라벨 모델의 출력 3개
VAL_PEOPLE = {"P01", "Y01", "Y08", "Y09"}              # p2와 같은 순서로 창을 만들기 위해 필요
SEEDS = (42, 43, 44)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 복합 오류 학습 영상: 한 사람에 하나씩 (이전에 학습에서 뺐던 영상)
MULTI_TRAIN = {
    "X05_r1": ("forward_lean", "shallow"), "Y20_r2": ("forward_lean", "shallow"),
    "Y23_r1": ("forward_lean", "shallow"), "Y28_r1": ("forward_lean", "shallow"),
    "Y07_r1": ("shallow", "valgus"), "Y26_r1": ("shallow", "valgus"),
}
# 직접 촬영한 복합 오류 영상(shallow_05)에서 정면 1회, 측면 1회: (시작 초, 끝 초)
MULTI_TEST = {"multi_01": (3.3, 6.1), "multi_02": (21.9, 24.5)}
MULTI_TEST_LABEL = ("forward_lean", "shallow")


# ---------------------------------------------------------------- 데이터
def prepare_multi():
    """복합 오류 영상에서 키포인트를 뽑는다. 이미 있으면 건너뛴다"""
    (MULTI_DIR / "train").mkdir(parents=True, exist_ok=True)
    (MULTI_DIR / "test").mkdir(parents=True, exist_ok=True)
    jobs = []
    for name in MULTI_TRAIN:
        if not (MULTI_DIR / "train" / f"{name}.npz").exists():
            jobs.append((VIDEO_DIR / "multi_error" / f"{name}.mp4", MULTI_DIR / "train", name))

    for name, (start, end) in MULTI_TEST.items():
        if (MULTI_DIR / "test" / f"{name}.npz").exists():
            continue
        (VIDEO_DIR / "test_multi").mkdir(exist_ok=True)
        out_path = VIDEO_DIR / "test_multi" / f"{name}.mp4"
        cap = cv2.VideoCapture(str(VIDEO_DIR / "test" / "shallow_05.mp4"))
        fps = cap.get(cv2.CAP_PROP_FPS)
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        t = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if start <= t / fps <= end:
                writer.write(frame)
            t += 1
        cap.release()
        writer.release()
        jobs.append((out_path, MULTI_DIR / "test", name))

    if jobs:
        from p1_create_raw_keypoints import extract_3d_keypoints   # 영상이 있을 때만 필요
        for video, out_dir, name in jobs:
            extract_3d_keypoints(str(video), str(out_dir), name)


def knee_gap_2d(path, length):
    """화면에서 (무릎 간격 - 발목 간격) / 몸통 길이. 무릎이 모이면 0 이하, 벌어지면 +"""
    file = np.load(path, allow_pickle=True)
    q = file["image_landmarks"]
    frames = np.unique(q[:, 0]).astype(int)
    points = np.stack([q[q[:, 0] == f][:, 2:4] for f in frames])      # (T, 33, 2)

    torso = np.linalg.norm(points[:, [11, 12]].mean(1) - points[:, [23, 24]].mean(1), axis=1)
    knee = np.abs(points[:, 25, 0] - points[:, 26, 0])
    ankle = np.abs(points[:, 27, 0] - points[:, 28, 0])
    gap = (knee - ankle) / np.percentile(torso, 90)                   # 사람 크기로 나눈다

    # load_raw_keypoints와 같은 30fps 시점으로 맞춘다
    step = float(file["fps"]) / TARGET_FPS
    times = np.arange(frames[0], frames[-1] + 1e-6, step)
    return np.interp(times, frames, gap)[:length]


def load_clip(path, labels):
    motion = load_raw_keypoints(path)
    angle = angle_features(motion)                                    # (T, 10)
    gap = knee_gap_2d(path, len(angle))[:, None]
    feats = {"coord": motion.reshape(len(motion), 99),
             "angle": angle,
             "angle+2D": np.concatenate([angle, gap], axis=1)}        # (T, 11)
    starts = range(0, len(angle) - SEQ_LENGTH + 1, STRIDE)
    deep = (angle[:, 1] + angle[:, 4]).argmax()                       # 가장 깊이 앉은 순간
    return {"name": path.stem, "person": person_id(path), "labels": labels,
            "thigh": 90 - (angle[deep, 1] + angle[deep, 4]) / 2 * 180,  # 허벅지가 수평보다 위인 각도
            "lean": angle[deep, 7] * 180,                             # 상체 - 정강이
            **{k: np.asarray([f[s:s + SEQ_LENGTH] for s in starts], dtype=np.float32)
               for k, f in feats.items()}}


def load_all():
    paths = [p for name in NAMES for p in sorted((INPUT_DIR / name).glob("*.npz"))]
    paths.sort(key=lambda p: person_id(p) in VAL_PEOPLE)
    single = [load_clip(p, (p.parent.name,)) for p in paths]
    multi = [load_clip(MULTI_DIR / "train" / f"{n}.npz", lab) for n, lab in MULTI_TRAIN.items()]
    test = [load_clip(p, (p.parent.name,)) for n in NAMES for p in sorted((TEST_DIR / n).glob("*.npz"))]
    multi_test = [load_clip(MULTI_DIR / "test" / f"{n}.npz", MULTI_TEST_LABEL) for n in MULTI_TEST]
    return single, multi, test, multi_test


# ---------------------------------------------------------------- 학습과 예측
def train_model(clips, kind, model_class, multi, seed):
    """multi=False: 4개 중 하나 / multi=True: 오류 3개를 각각 있다, 없다로 답한다"""
    X = np.concatenate([c[kind] for c in clips])
    if multi:
        y = np.asarray([[e in c["labels"] for e in ERRORS] for c in clips for _ in c[kind]], dtype=np.float32)
        weight = (len(y) - y.sum(0)) / y.sum(0)                       # 드문 오류에 더 큰 가중치
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, dtype=torch.float32).to(DEVICE))
    else:
        y = np.asarray([NAMES.index(c["labels"][0]) for c in clips for _ in c[kind]], dtype=np.int64)
        counts = np.bincount(y, minlength=len(NAMES))
        weight = counts.sum() / (len(NAMES) * counts)
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weight, dtype=torch.float32).to(DEVICE))

    torch.manual_seed(seed)
    model = model_class(X.shape[1] * X.shape[2], len(ERRORS) if multi else len(NAMES)).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loader = DataLoader(TensorDataset(torch.tensor(X), torch.tensor(y)), batch_size=BATCH_SIZE, shuffle=True)
    model.train()
    for _ in range(EPOCHS):
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()
    return model.eval()


def predict(model, clip, kind, multi):
    """영상의 답(라벨 묶음), 창마다의 확률. 영상의 답은 모든 창의 확률 평균으로 정한다"""
    with torch.no_grad():
        out = model(torch.tensor(clip[kind]).to(DEVICE))
        prob = (torch.sigmoid(out) if multi else torch.softmax(out, dim=1)).cpu().numpy()
    return decide(prob.mean(axis=0), multi), prob


def decide(prob, multi):
    if not multi:
        return (NAMES[prob.argmax()],)
    found = tuple(e for e, p in zip(ERRORS, prob) if p >= 0.5)
    return found or ("correct",)                                      # 오류가 하나도 없으면 정자세


# ---------------------------------------------------------------- 교차 검증
def cross_validate(single, extra, kind, model_class=ActionCNN, multi=False):
    y = np.asarray([NAMES.index(c["labels"][0]) for c in single for _ in c[kind]])
    people = np.asarray([c["person"] for c in single for _ in c[kind]])
    window, video, both, pair_log = [], [], [], {c["name"]: [] for c in extra}
    cm = np.zeros((len(NAMES), len(NAMES)), dtype=int)
    errors = np.zeros((len(ERRORS), 3), dtype=int)                    # 맞게 찾음, 놓침, 잘못 찾음

    for seed in SEEDS:
        folds = make_folds(y, people, 5, seed)
        fold_of = dict(zip(people, folds))
        # 복합 오류 영상의 사람도 한 묶음에만 넣는다
        fold_of.update({c["person"]: (i + seed) % 5 for i, c in enumerate(extra)})
        right_w, right_v, right_b = [], [], []

        for k in range(5):
            train = [c for c in single + extra if fold_of[c["person"]] != k]
            model = train_model(train, kind, model_class, multi, seed)
            for c in single + extra:
                if fold_of[c["person"]] != k:
                    continue
                pred, prob = predict(model, c, kind, multi)
                if multi:
                    for i, e in enumerate(ERRORS):
                        t, p = e in c["labels"], e in pred
                        errors[i] += (t and p, t and not p, p and not t)
                if len(c["labels"]) == 2:
                    right_b.append(set(pred) == set(c["labels"]))
                    pair_log[c["name"]].append("+".join(pred))
                    continue
                right_v.append(pred == c["labels"])
                true = NAMES.index(c["labels"][0])
                for row in prob:
                    one = decide(row, multi)
                    right_w.append(one == c["labels"])
                    if len(one) == 1:
                        cm[true, NAMES.index(one[0])] += 1
        window.append(np.mean(right_w))
        video.append(np.mean(right_v))
        both.append(sum(right_b))

    return {"window": window, "video": video, "both": both, "cm": cm, "errors": errors, "pairs": pair_log}


def show(title, r):
    print(f"\n[{title}]")
    print(f"  창 정확도   {np.mean(r['window']):.2%}  (시드별 " + " / ".join(f"{v:.2%}" for v in r["window"]) + ")")
    print(f"  영상 정확도 {np.mean(r['video']):.2%}  (시드별 " + " / ".join(f"{v:.2%}" for v in r["video"]) + ")")


def show_cm(cm):
    print(" " * 14 + "".join(f"{n:>14}" for n in NAMES))
    for i, n in enumerate(NAMES):
        print(f"{n:>14}" + "".join(f"{v:>14}" for v in cm[i]))


# ---------------------------------------------------------------- 테스트
def test_model(model, clips, kind, multi):
    right = 0
    for c in clips:
        pred, prob = predict(model, c, kind, multi)
        ok = set(pred) == set(c["labels"])
        right += ok
        mean = prob.mean(axis=0)
        detail = "  ".join(f"{n} {p:.0%}" for n, p in zip(ERRORS if multi else NAMES, mean))
        print(f"  {'O' if ok else 'X'} {c['name']:<16} 정답 {'+'.join(c['labels']):<22} "
              f"예측 {'+'.join(pred):<30} {detail}  | 허벅지 {c['thigh']:.0f}도, 숙임 {c['lean']:.0f}도")
    print(f"  => {right}/{len(clips)} = {right / len(clips):.1%}")


def save(model, kind, multi, name):
    torch.save({"model": model.state_dict(), "kind": kind, "multi": bool(multi)}, MODEL_DIR / name)
    print(f"  저장: checkpoints/{name}")


def main():
    prepare_multi()
    single, multi, test, multi_test = load_all()
    print(f"학습 영상 {len(single)}개, 복합 오류 {len(multi)}개 | 테스트 {len(test)}개, 복합 오류 {len(multi_test)}개")

    print("\n===== 교차 검증 (같은 영상, 같은 묶음으로 비교) =====")
    show("베이스라인 MLP + 좌표", cross_validate(single, [], "coord", ActionMLP))
    show("MLP + 각도", cross_validate(single, [], "angle", ActionMLP))
    base = cross_validate(single, [], "angle")
    show("실험 10: 1D-CNN + 각도 10개", base)
    plus = cross_validate(single, [], "angle+2D")
    show("실험 11: 2D 무릎 간격 추가 (특징 11개)", plus)
    show_cm(plus["cm"])

    # 미리 정한 규칙: 영상 정확도 평균이 실험 10보다 높을 때만 채택
    kind = "angle+2D" if np.mean(plus["video"]) > np.mean(base["video"]) else "angle"
    print(f"\n-> 실험 11 {'채택' if kind == 'angle+2D' else '채택하지 않음 (되돌림)'}")

    r = cross_validate(single, multi, kind, multi=True)
    show(f"실험 12: 다중 라벨 ({kind})", r)
    print("  오류별 [맞게 찾음, 놓침, 잘못 찾음] (시드 3개 합)")
    for e, v in zip(ERRORS, r["errors"]):
        print(f"    {e:<14}{v.tolist()}")
    print(f"  복합 오류 {len(multi)}개 중 두 오류를 정확히 찾은 수: 시드별 {r['both']}")
    for name, preds in r["pairs"].items():
        print(f"    {name} 정답 {'+'.join(MULTI_TRAIN[name])}: {preds}")

    # 미리 정한 규칙: 단일 영상 정확도가 3%p 넘게 떨어지지 않고, 복합 오류의 절반 이상을 정확히 찾으면 채택
    best = max(np.mean(plus["video"]), np.mean(base["video"]))
    adopt = np.mean(r["video"]) >= best - 0.03 and np.mean(r["both"]) >= len(multi) / 2
    print(f"\n-> 실험 12 {'채택' if adopt else '채택하지 않음 (단일 오류 모델을 최종으로 둠)'}")

    print("\n===== 테스트 (모델을 고른 뒤 확인만 한다) =====")
    print(f"\n[단일 오류 모델, {kind}]")
    one = train_model(single, kind, ActionCNN, False, 42)
    test_model(one, test, kind, False)
    save(one, kind, False, "p6_single.pth")

    print(f"\n[다중 라벨 모델, {kind}]")
    many = train_model(single + multi, kind, ActionCNN, True, 42)
    test_model(many, test, kind, True)
    print("  직접 촬영한 복합 오류")
    test_model(many, multi_test, kind, True)
    save(many, kind, True, "p6_multi.pth")

    # 채택된 모델을 음성 데모(p7)가 쓴다
    print(f"\n최종 모델: {'다중 라벨' if adopt else '단일 오류'}, 입력 {kind}")
    save(many if adopt else one, kind, adopt, "final_model.pth")


if __name__ == "__main__":
    main()
