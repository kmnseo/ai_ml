"""
정면 영상을 무릎 모임으로 착각하는 원인 확인: 발을 벌린 너비
  발을 넓게 벌리면 무릎이 정상이어도 무릎 간격이 발목 간격보다 좁아질 수 있다.
  엉덩이가 가장 낮은 순간의 간격 비와 발 너비를 학습 영상과 테스트 영상에서 비교한다.
모델은 바꾸지 않고 재기만 한다. (p5_review.py를 먼저 실행해야 촬영 방향을 읽을 수 있다)
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
NAMES = ["correct", "forward_lean", "shallow", "valgus"]
TEST_FRONT = ["correct_03", "correct_05", "forward_lean_03", "shallow_02", "shallow_04", "shallow_06",
              "valgus_01", "valgus_02", "valgus_03", "valgus_04"]


def measure(path):
    q = np.load(path, allow_pickle=True)["image_landmarks"]
    points = np.stack([q[q[:, 0] == f][:, 2:4] for f in np.unique(q[:, 0])])      # (T, 33, 2)
    low = points[:, [23, 24], 1].mean(axis=1).argmax()                            # 엉덩이가 가장 낮은 순간
    knee = abs(points[low, 25, 0] - points[low, 26, 0])
    ankle = abs(points[low, 27, 0] - points[low, 28, 0])
    shoulder = np.median(np.abs(points[:, 11, 0] - points[:, 12, 0]))
    return knee / ankle, ankle / shoulder


def show(title, folder, names):
    print(f"\n[{title}]  무릎/발목 간격 비, 발 너비/어깨너비")
    widths = []
    for label in NAMES:
        for path in sorted((folder / label).glob("*.npz")):
            if path.stem in names:
                ratio, width = measure(path)
                widths.append(width)
                print(f"  {label:<13} {path.stem:<16} {ratio:.2f}   {width:.2f}배")
    print(f"  발 너비 범위: {min(widths):.2f}~{max(widths):.2f}배 ({len(widths)}개)")


table = pd.read_csv(ROOT / "data" / "output" / "cv_clips.csv", encoding="utf-8-sig")
show("학습, 정면", ROOT / "data" / "raw_keypoints", set(table[table["view"] == "front"]["clip"]))
show("테스트, 정면", ROOT / "data" / "test_keypoints", TEST_FRONT)
