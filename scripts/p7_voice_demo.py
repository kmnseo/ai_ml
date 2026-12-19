"""
스쿼트 영상에 예측, 확신도, 음성 피드백을 넣은 데모 영상을 만든다.
  ▷ 실행                 : 테스트 영상 전체 -> data/output/demo.mp4
  --video 영상.mp4        : 새 영상 하나     -> data/output/feedback_영상.mp4
필요한 패키지: pip install imageio-ffmpeg
음성은 Windows의 한국어 음성으로 만들고 assets/voice에 저장해 다시 쓴다.
"""
from pathlib import Path
import argparse
import base64
import subprocess
import sys
import wave

import cv2
import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from p2_create_dataset import SEQ_LENGTH, STRIDE, TARGET_FPS
from p3_train_mlp import ActionCNN
from p6_improve import (DEVICE, ERRORS, MULTI_DIR, MULTI_TEST, MULTI_TEST_LABEL, NAMES,
                        TEST_DIR, VIDEO_DIR, decide, load_clip, predict)

MODEL_PATH = ROOT / "checkpoints" / "final_model.pth"      # p6이 저장한 최종 모델
OUTPUT_DIR = ROOT / "data" / "output"
VOICE_DIR = ROOT / "assets" / "voice"

# 자세마다 들려줄 말. 바꾸면 assets/voice의 wav를 지우고 다시 실행한다
MESSAGES = {
    "correct": "잘하고 있습니다.",
    "forward_lean": "상체를 조금 더 세워보세요.",
    "shallow": "조금 더 깊이 앉아보세요.",
    "valgus": "발과 무릎을 더 벌려보세요.",
}
KOREAN = {"correct": "정자세", "forward_lean": "상체 과다 숙임", "shallow": "얕은 스쿼트", "valgus": "무릎 모임"}
BONES = [(11, 12), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28),
         (11, 13), (13, 15), (12, 14), (14, 16)]

BLUR_FACE = True             # 촬영한 사람의 얼굴을 흐리게
W, H, FPS = 720, 1280, 30
RATE = 22050                 # 음성 샘플링 속도
GREEN, RED, WHITE, YELLOW = (90, 220, 90), (255, 80, 80), (255, 255, 255), (255, 220, 90)   # RGB


# ---------------------------------------------------------------- 음성
def voice(key):
    """문장 하나를 wav로 만들고 소리 값을 돌려준다. 이미 만든 wav가 있으면 그대로 쓴다"""
    path = VOICE_DIR / f"{key}.wav"
    if not path.exists():
        VOICE_DIR.mkdir(parents=True, exist_ok=True)
        script = f"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$v = $s.GetInstalledVoices() | Where-Object {{ $_.VoiceInfo.Culture.Name -eq 'ko-KR' }} | Select-Object -First 1
$s.SelectVoice($v.VoiceInfo.Name)
$f = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo({RATE}, 'Sixteen', 'Mono')
$s.SetOutputToWaveFile('{path}', $f)
$s.Speak('{MESSAGES[key]}')
$s.Dispose()
"""
        code = base64.b64encode(script.encode("utf-16-le")).decode()
        subprocess.run(["powershell", "-NoProfile", "-EncodedCommand", code], check=True, capture_output=True)
    with wave.open(str(path)) as f:
        return np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16)


# ---------------------------------------------------------------- 그리기
def font(size):
    for name in ("malgunbd.ttf", "malgun.ttf", "AppleSDGothicNeo.ttc", "NanumGothic.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    raise RuntimeError("한글 글꼴을 찾지 못했습니다.")


BIG, MID, SMALL = font(44), font(34), font(28)


def korean(labels):
    return " + ".join(KOREAN[x] for x in labels)


def answer(prob, labels, multi):
    """답한 자세와 확신도를 한 줄로: 상체 과다 숙임 73% + 얕은 스쿼트 61%"""
    if not multi:
        return f"{KOREAN[labels[0]]} {prob.max():.0%}"
    if labels == ("correct",):
        return f"{KOREAN['correct']} {1 - prob.max():.0%}"
    return " + ".join(f"{KOREAN[x]} {prob[ERRORS.index(x)]:.0%}" for x in labels)


def draw_body(frame, q, color):
    """얼굴을 흐리게 하고 관절을 그린다"""
    if BLUR_FACE:
        cx, cy = q[:11].mean(0)
        body = max(np.linalg.norm(q[11] - q[12]), 0.6 * np.linalg.norm(q[11] - q[23]))
        r = int(0.45 * body)
        y0, y1 = max(0, int(cy) - r), max(0, int(cy) + r)
        x0, x1 = max(0, int(cx) - r), max(0, int(cx) + r)
        if frame[y0:y1, x0:x1].size:
            frame[y0:y1, x0:x1] = cv2.GaussianBlur(frame[y0:y1, x0:x1], (0, 0), max(1, r * 0.35))
    width = max(2, min(frame.shape[:2]) // 160)
    for a, b in BONES:
        cv2.line(frame, tuple(map(int, q[a])), tuple(map(int, q[b])), color[::-1], width, cv2.LINE_AA)


def fit(frame):
    """어떤 크기의 영상이든 720x1280 화면 가운데에 넣는다"""
    h, w = frame.shape[:2]
    s = min(W / w, H / h)
    small = cv2.resize(frame, (int(w * s), int(h * s)))
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    y, x = (H - small.shape[0]) // 2, (W - small.shape[1]) // 2
    canvas[y:y + small.shape[0], x:x + small.shape[1]] = small
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def caption(image, pred_text, true, color, message=None):
    image = Image.fromarray(image)
    d = ImageDraw.Draw(image)
    d.rectangle((0, 0, W, 130), fill=(25, 25, 25))
    line = f"예측: {pred_text}"
    size = 34
    while size > 18 and d.textlength(line, font=font(size)) > W - 40:   # 길면 글자를 줄인다
        size -= 2
    d.text((20, 12), line, font=font(size), fill=color)
    if true:
        d.text((20, 70), f"정답: {korean(true)}", font=SMALL, fill=WHITE)
    if message:
        lines = message.split("\n")
        top = H - 70 - 62 * len(lines)
        d.rectangle((0, top - 24, W, H), fill=(25, 25, 25))
        for i, line in enumerate(lines):
            d.text((W / 2, top + 62 * i), line, font=BIG, fill=YELLOW, anchor="ma")
    return np.asarray(image)


def intro():
    image = Image.new("RGB", (W, H), (20, 40, 70))
    d = ImageDraw.Draw(image)
    d.text((W / 2, 400), "스쿼트 자세 음성 피드백", font=BIG, fill=WHITE, anchor="ma")
    for i, n in enumerate(NAMES):
        d.text((W / 2, 530 + 70 * i), KOREAN[n], font=MID, fill=YELLOW, anchor="ma")
    return np.asarray(image)


# ---------------------------------------------------------------- 영상 하나
def read_frames(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return frames, fps


def play(video_path, npz_path, true, model, kind, multi):
    """화면(프레임 목록)과 음성, 음성이 시작되는 프레임 번호를 만든다"""
    clip = load_clip(npz_path, true or ("correct",))
    if len(clip[kind]) == 0:
        raise RuntimeError(f"1초보다 짧은 영상입니다: {video_path}")
    final, probs = predict(model, clip, kind, multi)

    q = np.load(npz_path, allow_pickle=True)["image_landmarks"]
    points = {int(f): q[q[:, 0] == f][:, 2:4] for f in np.unique(q[:, 0])}
    first = min(points)
    frames, fps = read_frames(video_path)

    def color(pred):
        return WHITE if not true else GREEN if set(pred) == set(true) else RED

    out = []
    for i in range(int(len(frames) / fps * FPS)):
        t = min(int(i * fps / FPS), len(frames) - 1)
        # 이 프레임이 가운데에 가장 가까운 창의 예측을 보여 준다
        k = round(((t - first) * TARGET_FPS / fps - SEQ_LENGTH / 2) / STRIDE)
        prob = probs[min(max(k, 0), len(probs) - 1)]
        pred = decide(prob, multi)
        frame = frames[t].copy()
        if t in points:
            draw_body(frame, points[t], color(pred))
        elif BLUR_FACE:                                  # 사람을 놓친 프레임은 전체를 흐리게
            frame = cv2.GaussianBlur(frame, (0, 0), 15)
        out.append(caption(fit(frame), answer(prob, pred, multi), true, color(pred)))

    # 동작이 끝나면 가장 깊이 앉은 장면에서 멈추고, 영상 전체의 답을 말로 알려 준다
    bottom = max((t for t in points if t < len(frames)), key=lambda t: points[t][[23, 24], 1].mean())
    frame = frames[bottom].copy()
    draw_body(frame, points[bottom], color(final))
    still = caption(fit(frame), answer(probs.mean(axis=0), final, multi), true, color(final),
                    "\n".join(MESSAGES[x] for x in final))
    gap = np.zeros(RATE // 5, dtype=np.int16)
    sound = np.concatenate([x for key in final for x in (voice(key), gap)])
    start = len(out)
    out += [still] * int(np.ceil((len(sound) / RATE + 0.5) * FPS))
    print(f"  {Path(video_path).stem:<16} 예측 {korean(final)}" + (f" / 정답 {korean(true)}" if true else ""))
    return out, sound, start


# ---------------------------------------------------------------- 저장
def make_video(jobs, out_path, model, kind, multi, with_intro):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    silent, wav = OUTPUT_DIR / "_silent.mp4", OUTPUT_DIR / "_voice.wav"
    writer = imageio_ffmpeg.write_frames(str(silent), (W, H), fps=FPS, codec="libx264", macro_block_size=2)
    writer.send(None)
    total, sounds = 0, []
    if with_intro:
        for _ in range(3 * FPS):
            writer.send(intro_image.tobytes())
        total = 3 * FPS
    for video_path, npz_path, true in jobs:
        frames, sound, start = play(video_path, npz_path, true, model, kind, multi)
        sounds.append((total + start, sound))
        for frame in frames:
            writer.send(np.ascontiguousarray(frame).tobytes())
        total += len(frames)
    writer.close()

    # 음성을 영상의 알맞은 시각에 놓는다
    track = np.zeros(int(total / FPS * RATE) + RATE, dtype=np.int16)
    for start, sound in sounds:
        a = int(start / FPS * RATE)
        track[a:a + len(sound)] = sound
    with wave.open(str(wav), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(track.tobytes())

    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(silent), "-i", str(wav),
                    "-c:v", "copy", "-c:a", "aac", "-shortest", str(out_path)], check=True)
    silent.unlink()
    wav.unlink()
    print(f"\n길이 {total / FPS:.0f}초 -> {out_path}")


intro_image = intro()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", help="새 영상 하나에 음성 피드백을 넣는다")
    args = parser.parse_args()

    saved = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    kind, multi = saved["kind"], saved["multi"]
    n_features = {"angle": 10, "angle+2D": 11}[kind]
    model = ActionCNN(SEQ_LENGTH * n_features, len(ERRORS) if multi else len(NAMES)).to(DEVICE)
    model.load_state_dict(saved["model"])
    model.eval()
    print(f"모델: {'다중 라벨' if multi else '단일 오류'}, 입력 {kind}")

    if args.video:
        from p1_create_raw_keypoints import extract_3d_keypoints
        video = Path(args.video)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        extract_3d_keypoints(str(video), str(OUTPUT_DIR), "_input")
        npz = OUTPUT_DIR / "_input.npz"
        make_video([(video, npz, None)], OUTPUT_DIR / f"feedback_{video.stem}.mp4", model, kind, multi, False)
        npz.unlink()
        return

    jobs = [(VIDEO_DIR / "test" / n / f"{p.stem}.mp4", p, (n,))
            for n in NAMES for p in sorted((TEST_DIR / n).glob("*.npz"))]
    if multi:                                            # 다중 라벨 모델이면 복합 오류도 보여 준다
        jobs += [(VIDEO_DIR / "test_multi" / f"{n}.mp4", MULTI_DIR / "test" / f"{n}.npz", MULTI_TEST_LABEL)
                 for n in MULTI_TEST]
    jobs = [j for j in jobs if j[0].exists()]
    if not jobs:
        raise RuntimeError("원본 영상이 없습니다. 영상은 레포에 없으므로 --video로 새 영상을 넣어 주세요.")
    make_video(jobs, OUTPUT_DIR / "demo.mp4", model, kind, multi, True)


if __name__ == "__main__":
    main()
