"""
실험 16: 발 너비에 따라 무릎 기준을 다르게 정하기
  문제: 발을 넓게 벌리면 무릎이 정상이어도 무릎/발목 간격 비가 작아져 무릎 모임으로 답한다 (p11)
  변경: 정면 학습 영상을 발이 좁은 쪽과 넓은 쪽으로 나누고, 기준 값을 따로 정한다.
        간격 비가 기준보다 크면(무릎이 충분히 벌어져 있으면) 무릎 모임이라고 답하지 않는다
기준은 학습 묶음에서만 정하고 검증 묶음에 적용한다. 테스트 영상은 기준을 정하는 데 쓰지 않는다.
"""
import numpy as np
import torch

import p6_improve as p6
from p6_improve import DEVICE, NAMES, SEEDS, ActionCNN, load_all, make_folds, predict, train_model
from p2_create_dataset import INPUT_DIR
from p7_voice_demo import FRONT_MIN, MODEL_PATH, apply_knee_rule, knee_measure, shown_windows

KIND = "angle+2D"
TITLES = ["실험 15: 기준 없음", "참고: 발 너비와 상관없이 기준 하나", "실험 16: 발 너비별 기준 두 개"]


def best_limit(clips):
    """무릎 모임과 나머지를 가장 적게 틀리며 나누는 값. 같으면 두 영상의 사이가 가장 넓은 곳"""
    ratio = np.asarray([c["ratio"] for c in clips])
    valgus = np.asarray([c["labels"][0] == "valgus" for c in clips])
    if not valgus.any() or valgus.all():
        return None
    r = np.sort(ratio)
    choices = [(((ratio <= m) != valgus).sum(), a - b, m) for a, b, m in zip(r[:-1], r[1:], (r[:-1] + r[1:]) / 2)]
    return float(min(choices)[2])


def make_rule(clips, by_width):
    front = [c for c in clips if c["front"] >= FRONT_MIN]
    one = best_limit(front)
    if not by_width:
        return {"split": 0.0, "narrow": one, "wide": one}
    split = float(np.median([c["width"] for c in front]))             # 발 너비의 가운데 값으로 나눈다
    narrow = best_limit([c for c in front if c["width"] <= split])
    wide = best_limit([c for c in front if c["width"] > split])
    return {"split": split, "narrow": narrow or one, "wide": wide or one}


def prepare(clips, folder):
    for c in clips:
        c["path"] = folder / c["labels"][0] / f"{c['name']}.npz"
        c["front"], c["ratio"], c["width"] = knee_measure(c["path"])


def answer(model, clip, rule):
    _, prob = predict(model, clip, KIND, False)
    prob = apply_knee_rule(prob, clip["path"], rule)
    return prob[shown_windows(clip["path"], len(prob))].mean(axis=0).argmax()


def text(rule):
    return f"발 너비 {rule['split']:.2f}배 이하면 {rule['narrow']:.2f}, 넘으면 {rule['wide']:.2f}"


def show_cm(cm):
    print(" " * 14 + "".join(f"{n:>14}" for n in NAMES) + f"{'맞힘':>10}")
    for i, n in enumerate(NAMES):
        print(f"{n:>14}" + "".join(f"{v:>14}" for v in cm[i]) + f"{cm[i, i] / cm[i].sum():>12.1%}")


def main():
    clips, _, test, _ = load_all()
    prepare(clips, INPUT_DIR)
    prepare(test, p6.TEST_DIR)
    y = np.asarray([NAMES.index(c["labels"][0]) for c in clips for _ in c[KIND]])
    people = np.asarray([c["person"] for c in clips for _ in c[KIND]])
    score = np.zeros((3, len(SEEDS)))
    cms = np.zeros((3, 4, 4), dtype=int)

    for s, seed in enumerate(SEEDS):
        fold_of = dict(zip(people, make_folds(y, people, 5, seed)))
        for k in range(5):
            train = [c for c in clips if fold_of[c["person"]] != k]
            model = train_model(train, KIND, ActionCNN, False, seed)
            rules = [None, make_rule(train, False), make_rule(train, True)]
            for c in clips:
                if fold_of[c["person"]] == k:
                    true = NAMES.index(c["labels"][0])
                    for m, rule in enumerate(rules):
                        pred = answer(model, c, rule)
                        cms[m, true, pred] += 1
                        score[m, s] += (pred == true) / len(clips)

    print("\n===== 교차 검증: 영상 정확도 =====")
    for title, row, cm in zip(TITLES, score, cms):
        print(f"\n[{title}]  {row.mean():.2%}  (시드별 " + " / ".join(f"{v:.2%}" for v in row) + ")")
        show_cm(cm)

    # 미리 정한 규칙: 실험 15보다 평균이 높고, 시드 3개 중 2개 이상에서도 높을 때만 채택
    adopt = bool(score[2].mean() > score[0].mean() + 1e-9 and (score[2] > score[0] + 1e-9).sum() >= 2)
    rule = make_rule(clips, True)
    print(f"\n학습 영상 전체로 정한 기준: {text(rule)}")
    print(f"-> 실험 16 {'채택' if adopt else '채택하지 않음 (되돌림)'}")

    saved = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    if not saved.get("sit_only"):
        raise RuntimeError("p10_shown_answer.py를 먼저 실행해 주세요.")
    saved["knee_rule"] = rule if adopt else None
    torch.save(saved, MODEL_PATH)
    print("  final_model.pth에 저장했다. 채택됐으면 p7을 다시 실행한다.")
    if not adopt:
        return

    print("\n===== 테스트 (채택한 뒤 확인만 한다) =====")
    model = ActionCNN(30 * 11, len(NAMES)).to(DEVICE)
    model.load_state_dict(saved["model"])
    model.eval()
    right = np.zeros(2, dtype=int)
    for c in test:
        a, b = answer(model, c, None), answer(model, c, rule)
        ok = [NAMES[a] == c["labels"][0], NAMES[b] == c["labels"][0]]
        right += ok
        info = f"간격 비 {c['ratio']:.2f}, 발 너비 {c['width']:.2f}배" if c["front"] >= FRONT_MIN else "측면 (기준을 쓰지 않음)"
        print(f"  {'O' if ok[1] else 'X'} {c['name']:<16} 실험 15 {NAMES[a]:<14} 실험 16 {NAMES[b]:<14} {info}")
    print(f"  => 실험 15 {right[0]}/{len(test)}, 실험 16 {right[1]}/{len(test)}")


if __name__ == "__main__":
    main()
