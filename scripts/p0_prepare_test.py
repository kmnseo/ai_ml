from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = ROOT / "data" / "raw_videos" / "test"

# 여러 번 앉은 영상은 방향마다 한 번씩만 잘라 쓴다: 원본 이름 -> [(저장할 이름, 시작 초, 끝 초)]
CUTS = {
    "forward_lean_03": [("forward_lean_03", 3.3, 6.5),      # 정면
                        ("forward_lean_04", 14.9, 18.0)],   # 측면
    "valgus_04": [("valgus_04", 3.8, 6.5)],                 # 정면
    "shallow_05": [],  # 상체 숙임이 섞여서 쓰지 않는다
    "shallow_06": [("shallow_06", 3.4, 6.1),                # 정면
                   ("shallow_07", 13.2, 16.4)],             # 측면
}

# test/correct_01.mp4 -> test/correct/correct_01.mp4 (원본은 그대로 둔다)
for path in sorted(TEST_DIR.glob("*.mp4")):
    class_name = path.stem.rsplit("_", 1)[0]
    (TEST_DIR / class_name).mkdir(exist_ok=True)

    for name, start, end in CUTS.get(path.stem, [(path.stem, 0, float("inf"))]):
        cap = cv2.VideoCapture(str(path))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        # 모두 세로로 촬영했으므로, 가로 영상은 옆으로 누운 것이다
        rotate = w > h
        size = (h, w) if rotate else (w, h)
        out_path = TEST_DIR / class_name / f"{name}.mp4"
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

        t = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if start <= t / fps <= end:
                writer.write(cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE) if rotate else frame)
            t += 1

        cap.release()
        writer.release()
        print(f"{path.name}: {'90도 회전' if rotate else '그대로'} -> {class_name}/{out_path.name}")