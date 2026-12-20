"""
실험 14: 가장 깊이 앉은 순간 앞뒤의 20프레임만 학습하고 판단하기
  문제: 서 있거나 내려가는 구간에도 영상의 라벨이 붙어 있다.
        그래서 서 있어도 답을 내고, 내려가는 과정을 얕은 스쿼트로 착각할 수 있다
  변경: 영상 전체의 30프레임 구간들 -> 가장 깊이 앉은 순간을 가운데에 둔 20프레임
        (2프레임씩 옮긴 5개를 만들어 학습하고, 답은 5개의 평균으로 정한다)
특징 11개와 1D-CNN의 구조는 그대로 둔다. 채택은 테스트가 아니라 교차 검증으로 정한다.
"""
import numpy as np
import torch

import p6_improve as p6
from p6_improve import NAMES, SEEDS, ActionCNN, load_all, make_folds, predict, train_model
from p2_create_dataset import INPUT_DIR, angle_features, load_raw_keypoints

LENGTH = 20
SHIFTS = (-4, -2, 0, 2, 4)


class BottomCNN(ActionCNN):
    """ActionCNN과 같은 구조. ActionCNN은 30프레임을 기준으로 특징 수를 계산하므로 맞춰 준다"""
    def __init__(self, input_size, num_classes=4):
        super().__init__(input_size // LENGTH * 30, num_classes)


def add_bottom(clip, path):
    """clip["bottom"]: 가장 깊이 앉은 순간 주변의 (5, 20, 11)"""
    angle = angle_features(load_raw_keypoints(path))
    feat = np.concatenate([angle, p6.knee_gap_2d(path, len(angle))[:, None]], axis=1)
    deep = (angle[:, 1] + angle[:, 4]).argmax()
    windows = []
    for shift in SHIFTS:
        start = deep - LENGTH // 2 + shift
        index = np.clip(np.arange(start, start + LENGTH), 0, len(feat) - 1)   # 영상 끝을 넘으면 끝 프레임을 반복
        windows.append(feat[index])
    clip["bottom"] = np.asarray(windows, dtype=np.float32)


def show_cm(cm):
    print(" " * 14 + "".join(f"{n:>14}" for n in NAMES) + f"{'맞힘':>10}")
    for i, n in enumerate(NAMES):
        print(f"{n:>14}" + "".join(f"{v:>14}" for v in cm[i]) + f"{cm[i, i] / cm[i].sum():>12.1%}")


def main():
    clips, _, test, _ = load_all()
    for c in clips:
        add_bottom(c, INPUT_DIR / c["labels"][0] / f"{c['name']}.npz")
    for c in test:
        add_bottom(c, p6.TEST_DIR / c["labels"][0] / f"{c['name']}.npz")

    methods = [("실험 11: 영상 전체, 30프레임", "angle+2D", ActionCNN),
               ("실험 14: 가장 깊이 앉은 20프레임", "bottom", BottomCNN)]
    # 실험 11과 똑같은 사람 묶음을 쓴다
    y = np.asarray([NAMES.index(c["labels"][0]) for c in clips for _ in c["angle+2D"]])
    people = np.asarray([c["person"] for c in clips for _ in c["angle+2D"]])
    score = np.zeros((2, len(SEEDS)))
    cms = np.zeros((2, 4, 4), dtype=int)

    for s, seed in enumerate(SEEDS):
        fold_of = dict(zip(people, make_folds(y, people, 5, seed)))
        for k in range(5):
            train = [c for c in clips if fold_of[c["person"]] != k]
            for m, (_, kind, model_class) in enumerate(methods):
                model = train_model(train, kind, model_class, False, seed)
                for c in clips:
                    if fold_of[c["person"]] == k:
                        (pred,), _ = predict(model, c, kind, False)
                        cms[m, NAMES.index(c["labels"][0]), NAMES.index(pred)] += 1
                        score[m, s] += (pred == c["labels"][0]) / len(clips)

    print("\n===== 교차 검증: 영상 정확도 =====")
    for (title, _, _), row, cm in zip(methods, score, cms):
        print(f"\n[{title}]  {row.mean():.2%}  (시드별 " + " / ".join(f"{v:.2%}" for v in row) + ")")
        show_cm(cm)

    # 미리 정한 규칙: 평균이 더 높고, 시드 3개 중 2개 이상에서도 더 높을 때만 채택
    adopt = score[1].mean() > score[0].mean() + 1e-9 and (score[1] > score[0] + 1e-9).sum() >= 2
    print(f"\n-> 실험 14 {'채택' if adopt else '채택하지 않음 (되돌림)'}")
    if not adopt:
        return

    print("\n===== 테스트 (채택한 뒤 확인만 한다) =====")
    model = train_model(clips, "bottom", BottomCNN, False, 42)
    p6.test_model(model, test, "bottom", False)
    p6.save(model, "bottom", False, "p9_bottom.pth")


if __name__ == "__main__":
    main()
