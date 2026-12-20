"""
실험 15: 데모에 예측을 보여 준 구간만으로 답하기
  문제: 서 있을 때는 "준비 중"만 나오는데 마지막 답에는 그 구간도 들어가서,
        화면에 한 번도 나오지 않은 답이 나올 수 있다
  변경: 모든 구간의 평균 -> 앉은 동안 화면에 보여 준 구간의 평균
정확도를 높이려는 실험이 아니라 화면과 답을 맞추려는 실험이다.
채택하면 final_model.pth에 표시를 남기고, p7이 그 표시를 읽어 같은 방법으로 답한다.
"""
import numpy as np
import torch

import p6_improve as p6
from p6_improve import DEVICE, NAMES, SEEDS, ActionCNN, load_all, make_folds, predict, train_model
from p2_create_dataset import INPUT_DIR
from p7_voice_demo import MODEL_PATH, shown_windows

KIND = "angle+2D"
TITLES = ["실험 11: 모든 구간의 평균", "실험 15: 화면에 보여 준 구간의 평균"]


def two_answers(model, clip, folder):
    """두 방법의 답과, 화면에 나온 답의 목록"""
    _, prob = predict(model, clip, KIND, False)
    shown = prob[shown_windows(folder / clip["labels"][0] / f"{clip['name']}.npz", len(prob))]
    return (prob.mean(axis=0).argmax(), shown.mean(axis=0).argmax()), set(shown.argmax(axis=1))


def show_cm(cm):
    print(" " * 14 + "".join(f"{n:>14}" for n in NAMES) + f"{'맞힘':>10}")
    for i, n in enumerate(NAMES):
        print(f"{n:>14}" + "".join(f"{v:>14}" for v in cm[i]) + f"{cm[i, i] / cm[i].sum():>12.1%}")


def main():
    clips, _, test, _ = load_all()
    y = np.asarray([NAMES.index(c["labels"][0]) for c in clips for _ in c[KIND]])
    people = np.asarray([c["person"] for c in clips for _ in c[KIND]])
    score = np.zeros((2, len(SEEDS)))
    cms = np.zeros((2, 4, 4), dtype=int)
    unseen = np.zeros(2, dtype=int)                        # 화면에 나오지 않은 답을 낸 횟수

    for s, seed in enumerate(SEEDS):
        fold_of = dict(zip(people, make_folds(y, people, 5, seed)))
        for k in range(5):
            model = train_model([c for c in clips if fold_of[c["person"]] != k], KIND, ActionCNN, False, seed)
            for c in clips:
                if fold_of[c["person"]] == k:
                    true = NAMES.index(c["labels"][0])
                    answers, shown = two_answers(model, c, INPUT_DIR)
                    for m, pred in enumerate(answers):
                        cms[m, true, pred] += 1
                        score[m, s] += (pred == true) / len(clips)
                        unseen[m] += pred not in shown

    print("\n===== 교차 검증: 영상 정확도 =====")
    for title, row, cm, u in zip(TITLES, score, cms, unseen):
        print(f"\n[{title}]  {row.mean():.2%}  (시드별 " + " / ".join(f"{v:.2%}" for v in row) + ")")
        print(f"  화면에 나오지 않은 답을 낸 횟수: {u}/{cm.sum()}")
        show_cm(cm)

    # 미리 정한 규칙: 화면과 답이 어긋나는 횟수가 줄고, 정확도가 영상 1개(약 2%p)보다 많이 떨어지지 않으면 채택
    adopt = bool(unseen[1] < unseen[0] and score[0].mean() - score[1].mean() <= 1 / len(clips) + 1e-9)
    print(f"\n-> 실험 15 {'채택' if adopt else '채택하지 않음 (되돌림)'}")

    saved = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    saved["sit_only"] = adopt
    torch.save(saved, MODEL_PATH)
    print("  final_model.pth에 답하는 방법을 저장했다. 이제 p7을 실행하면 된다.")
    if not adopt:
        return

    print("\n===== 테스트 (채택한 뒤 확인만 한다) =====")
    model = ActionCNN(30 * 11, len(NAMES)).to(DEVICE)
    model.load_state_dict(saved["model"])
    model.eval()
    right = np.zeros(2, dtype=int)
    for c in test:
        answers, shown = two_answers(model, c, p6.TEST_DIR)
        ok = [NAMES[a] == c["labels"][0] for a in answers]
        right += ok
        print(f"  {'O' if ok[1] else 'X'} {c['name']:<16} 모든 구간 {NAMES[answers[0]]:<14} 보여 준 구간 {NAMES[answers[1]]:<14}"
              f" 화면: {', '.join(NAMES[i] for i in sorted(shown))}")
    print(f"  => 모든 구간 {right[0]}/{len(test)}, 보여 준 구간 {right[1]}/{len(test)}")


if __name__ == "__main__":
    main()
