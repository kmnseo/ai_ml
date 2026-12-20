"""
실험 13: 영상의 답을 가장 깊이 앉은 순간으로 정하기
  문제: correct_01은 가장 낮게 앉은 구간을 정자세로 맞혔는데, 평균을 내면 얕은 스쿼트가 된다
  변경: 모든 구간의 평균 -> 가장 깊이 앉은 순간이 들어 있는 구간 하나의 예측
모델은 그대로이고 답을 정하는 방법만 바꾼다. 채택은 테스트가 아니라 교차 검증으로 정한다.
"""
import numpy as np
import torch

from p6_improve import (DEVICE, MODEL_DIR, NAMES, SEEDS, ActionCNN,
                        load_all, make_folds, predict, train_model)

KIND = "angle+2D"                                      # 최종 모델(실험 11)의 입력


def bottom_window(clip):
    """가장 깊이 앉은 순간이 가운데에 가장 가깝게 들어 있는 구간의 번호"""
    depth = clip["angle"][:, :, 1] + clip["angle"][:, :, 4]           # (구간, 30) 양쪽 허벅지 각도의 합
    deepest = depth.max()
    middle = (depth.shape[1] - 1) / 2
    found = [(abs(t - middle), w) for w, t in zip(*np.where(depth == deepest))]
    return min(found)[1]


def two_answers(model, clip):
    """같은 예측에서 두 가지 방법으로 영상의 답을 정한다"""
    _, prob = predict(model, clip, KIND, False)
    return prob.mean(axis=0).argmax(), prob[bottom_window(clip)].argmax()


def show_cm(cm):
    print(" " * 14 + "".join(f"{n:>14}" for n in NAMES) + f"{'맞힘':>10}")
    for i, n in enumerate(NAMES):
        print(f"{n:>14}" + "".join(f"{v:>14}" for v in cm[i]) + f"{cm[i, i] / cm[i].sum():>12.1%}")


def main():
    clips, _, test, _ = load_all()
    y = np.asarray([NAMES.index(c["labels"][0]) for c in clips for _ in c[KIND]])
    people = np.asarray([c["person"] for c in clips for _ in c[KIND]])
    score = np.zeros((2, len(SEEDS)))                                 # (방법, 시드)
    cms = np.zeros((2, 4, 4), dtype=int)

    for s, seed in enumerate(SEEDS):
        fold_of = dict(zip(people, make_folds(y, people, 5, seed)))
        for k in range(5):
            model = train_model([c for c in clips if fold_of[c["person"]] != k], KIND, ActionCNN, False, seed)
            for c in clips:
                if fold_of[c["person"]] == k:
                    true = NAMES.index(c["labels"][0])
                    for m, pred in enumerate(two_answers(model, c)):
                        cms[m, true, pred] += 1
                        score[m, s] += (pred == true) / len(clips)

    print("===== 교차 검증: 영상 정확도 =====")
    titles = ["실험 11: 모든 구간의 평균", "실험 13: 가장 깊이 앉은 구간 하나"]
    for title, row, cm in zip(titles, score, cms):
        print(f"\n[{title}]  {row.mean():.2%}  (시드별 " + " / ".join(f"{v:.2%}" for v in row) + ")")
        show_cm(cm)

    # 미리 정한 규칙: 영상 정확도 평균이 실험 11보다 높을 때만 채택
    adopt = score[1].mean() > score[0].mean() + 1e-9
    print(f"\n-> 실험 13 {'채택' if adopt else '채택하지 않음 (되돌림)'}")
    if not adopt:
        return

    print("\n===== 테스트 (채택한 뒤 확인만 한다) =====")
    saved = torch.load(MODEL_DIR / "final_model.pth", map_location=DEVICE, weights_only=True)
    model = ActionCNN(30 * 11, len(NAMES)).to(DEVICE)
    model.load_state_dict(saved["model"])
    model.eval()
    right = np.zeros(2, dtype=int)
    for c in test:
        answer = two_answers(model, c)
        ok = [NAMES[a] == c["labels"][0] for a in answer]
        right += ok
        print(f"  {'O' if ok[1] else 'X'} {c['name']:<16} 평균 {NAMES[answer[0]]:<14} 가장 깊은 구간 {NAMES[answer[1]]}")
    print(f"  => 평균 {right[0]}/{len(test)}, 가장 깊은 구간 {right[1]}/{len(test)}")


if __name__ == "__main__":
    main()
