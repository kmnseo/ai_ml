from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# 이미 추출한 키포인트(npz)에 영상의 fps를 추가로 저장한다. 관절 값은 바꾸지 않는다
for split, folder in [("train", "raw_keypoints"), ("test", "test_keypoints")]:
    for path in sorted((ROOT / "data" / folder).glob("*/*.npz")):
        video = ROOT / "data" / "raw_videos" / split / path.parent.name / f"{path.stem}.mp4"
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()

        if fps <= 0:
            print(f"[경고] 영상을 열 수 없어 건너뜀: {video}")
            continue

        with np.load(path, allow_pickle=True) as data:
            arrays = {key: data[key] for key in data.files}
        arrays["fps"] = fps
        np.savez(path, **arrays)
        print(f"{split}/{path.parent.name}/{path.stem}: {fps:.2f} fps")
        