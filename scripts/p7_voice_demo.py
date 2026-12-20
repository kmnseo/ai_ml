"""
스쿼트 영상에 예측, 확신도, 음성 피드백을 넣은 데모 영상을 만든다.
  ▷ 실행                 : 테스트 영상 전체 -> data/output/demo.mp4
  --video 영상.mp4        : 새 영상 하나     -> data/output/feedback_영상.mp4
필요한 패키지: pip install imageio-ffmpeg
서 있거나 막 내려가는 동안에는 "준비 중"만 보여 주고, 앉은 동안에만 예측을 보여 준다.
마지막 답과 음성은 p10에서 채택되면 화면에 보여 준 구간만, 아니면 모든 구간의 평균으로 정한다.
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

from p2_create_dataset import SEQ_LENGTH, STRIDE, TARGET_FPS, angle_features, load_raw_keypoints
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

SIT_RATIO = 0.6              # 허벅지가 이 비율 이상 내려가면 앉은 것으로 본다 (p2의 squat_mask와 같은 기준)
FRONT_MIN = 0.45             # 어깨너비가 몸통 길이의 이 비율 이상이면 정면으로 본다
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


def caption(image, pred_text, true, color, message=None, title="예측"):
    image = Image.fromarray(image)
    d = ImageDraw.Draw(image)
    d.rectangle((0, 0, W, 130), fill=(25, 25, 25))
    line = f"{title}: {pred_text}" if pred_text else "준비 중 (앉으면 판단합니다)"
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


def sitting(npz_path):
    """30fps 시점마다 앉아 있는지 (True/False)"""
    angle = angle_features(load_raw_keypoints(npz_path))
    thigh = (angle[:, 1] + angle[:, 4]) / 2               # 허벅지 기울기 (서면 0, 수평이면 0.5)
    thigh = np.convolve(np.pad(thigh, 4, mode="edge"), np.ones(9) / 9, mode="valid")   # 9프레임 평균으로 깜빡임을 줄인다
    low, high = thigh.min(), thigh.max()
    return thigh >= low + SIT_RATIO * (high - low)


def window_of(i, n):
    """30fps 시점 i가 가운데에 가장 가까운 창의 번호 (창은 n개)"""
    return min(max(round((i - SEQ_LENGTH / 2) / STRIDE), 0), n - 1)


def shown_windows(npz_path, n):
    """앉은 동안 화면에 예측이 나오는 창의 번호"""
    return sorted({window_of(i, n) for i in np.flatnonzero(sitting(npz_path))})


def knee_measure(npz_path):
    """정면 정도(어깨너비/몸통), 가장 낮은 순간의 무릎/발목 간격 비, 발 너비/어깨너비"""
    q = np.load(npz_path, allow_pickle=True)["image_landmarks"]
    p = np.stack([q[q[:, 0] == f][:, 2:4] for f in np.unique(q[:, 0])])      # (T, 33, 2)
    low = p[:, [23, 24], 1].mean(axis=1).argmax()
    shoulder = np.median(np.abs(p[:, 11, 0] - p[:, 12, 0]))
    torso = np.percentile(np.linalg.norm(p[:, [11, 12]].mean(1) - p[:, [23, 24]].mean(1), axis=1), 90)
    knee, ankle = abs(p[low, 25, 0] - p[low, 26, 0]), abs(p[low, 27, 0] - p[low, 28, 0])
    return shoulder / torso, knee / (ankle + 1e-6), ankle / (shoulder + 1e-6)


def apply_knee_rule(probs, npz_path, rule):
    """정면에서 무릎이 발 너비별 기준보다 벌어져 있으면 무릎 모임의 확률을 0으로 한다 (p12에서 채택했을 때만)"""
    if not rule:
        return probs
    front, ratio, width = knee_measure(npz_path)
    limit = rule["narrow"] if width <= rule["split"] else rule["wide"]
    if front < FRONT_MIN or ratio <= limit:
        return probs
    probs = probs.copy()
    probs[:, NAMES.index("valgus")] = 0
    return probs / probs.sum(axis=1, keepdims=True)


def play(video_path, npz_path, true, model, kind, multi, sit_only, rule):
    """화면(프레임 목록)과 음성, 음성이 시작되는 프레임 번호를 만든다"""
    clip = load_clip(npz_path, true or ("correct",))
    if len(clip[kind]) == 0:
        raise RuntimeError(f"1초보다 짧은 영상입니다: {video_path}")
    final, probs = predict(model, clip, kind, multi)
    probs = apply_knee_rule(probs, npz_path, rule)
    final = decide(probs.mean(axis=0), multi)
    used = probs
    if sit_only:                                          # 화면에 보여 준 구간만으로 답한다
        used = probs[shown_windows(npz_path, len(probs))]
        final = decide(used.mean(axis=0), multi)

    q = np.load(npz_path, allow_pickle=True)["image_landmarks"]
    points = {int(f): q[q[:, 0] == f][:, 2:4] for f in np.unique(q[:, 0])}
    first = min(points)
    frames, fps = read_frames(video_path)
    sit = sitting(npz_path)

    def color(pred):
        return WHITE if not true else GREEN if set(pred) == set(true) else RED

    out = []
    for i in range(int(len(frames) / fps * FPS)):
        t = min(int(i * fps / FPS), len(frames) - 1)
        # 이 프레임이 가운데에 가장 가까운 창의 예측을 보여 준다
        now = min(max(round((t - first) * TARGET_FPS / fps), 0), len(sit) - 1)
        prob = probs[window_of(now, len(probs))]
        pred = decide(prob, multi)
        line_color = color(pred) if sit[now] else WHITE
        frame = frames[t].copy()
        if t in points:
            draw_body(frame, points[t], line_color)
        elif BLUR_FACE:                                  # 사람을 놓친 프레임은 전체를 흐리게
            frame = cv2.GaussianBlur(frame, (0, 0), 15)
        out.append(caption(fit(frame), answer(prob, pred, multi) if sit[now] else None, true, line_color))

    # 동작이 끝나면 가장 깊이 앉은 장면에서 멈추고, 영상 전체의 답을 말로 알려 준다
    bottom = max((t for t in points if t < len(frames)), key=lambda t: points[t][[23, 24], 1].mean())
    frame = frames[bottom].copy()
    draw_body(frame, points[bottom], color(final))
    still = caption(fit(frame), answer(used.mean(axis=0), final, multi), true, color(final),
                    "\n".join(MESSAGES[x] for x in final), title="최종 답")
    gap = np.zeros(RATE // 5, dtype=np.int16)
    sound = np.concatenate([x for key in final for x in (voice(key), gap)])
    start = len(out)
    out += [still] * int(np.ceil((len(sound) / RATE + 0.5) * FPS))
    print(f"  {Path(video_path).stem:<16} 예측 {korean(final)}" + (f" / 정답 {korean(true)}" if true else ""))
    return out, sound, start


# ---------------------------------------------------------------- 저장
def make_video(jobs, out_path, model, kind, multi, sit_only, rule):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    silent, wav = OUTPUT_DIR / "_silent.mp4", OUTPUT_DIR / "_voice.wav"
    writer = imageio_ffmpeg.write_frames(str(silent), (W, H), fps=FPS, codec="libx264", macro_block_size=2)
    writer.send(None)
    total, sounds = 0, []
    for video_path, npz_path, true in jobs:
        frames, sound, start = play(video_path, npz_path, true, model, kind, multi, sit_only, rule)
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", help="새 영상 하나에 음성 피드백을 넣는다")
    args = parser.parse_args()

    saved = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    kind, multi = saved["kind"], saved["multi"]
    sit_only = saved.get("sit_only", False)                # p10에서 채택되면 True
    n_features = {"angle": 10, "angle+2D": 11}[kind]
    model = ActionCNN(SEQ_LENGTH * n_features, len(ERRORS) if multi else len(NAMES)).to(DEVICE)
    model.load_state_dict(saved["model"])
    model.eval()
    rule = saved.get("knee_rule")                         # p12에서 채택되면 발 너비별 무릎 기준
    print(f"모델: {'다중 라벨' if multi else '단일 오류'}, 입력 {kind}, 답: {'앉은 구간' if sit_only else '모든 구간'}의 평균, 발 너비별 무릎 기준 {'사용' if rule else '없음'}")

    if args.video:
        from p1_create_raw_keypoints import extract_3d_keypoints
        video = Path(args.video)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        extract_3d_keypoints(str(video), str(OUTPUT_DIR), "_input")
        npz = OUTPUT_DIR / "_input.npz"
        make_video([(video, npz, None)], OUTPUT_DIR / f"feedback_{video.stem}.mp4", model, kind, multi, sit_only, rule)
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
    make_video(jobs, OUTPUT_DIR / "demo.mp4", model, kind, multi, sit_only, rule)


if __name__ == "__main__":
    main()
