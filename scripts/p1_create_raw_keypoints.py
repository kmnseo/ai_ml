# scripts/download_and_extract.py

import os
import sys
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose
def create_pose_model():
    # 영상마다 새 모델을 만들어 이전 영상의 추적 상태가 섞이지 않게 한다
    return mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

def download_youtube(url):
    from pytubefix import YouTube
    yt = YouTube(url)
    name = yt.title.replace(" ", "_").replace("/", "_")
    filepath = f"{RAW_VIDEO_DIR}/{name}.mp4"
    yt.streams.filter(file_extension='mp4').first().download(
        output_path=RAW_VIDEO_DIR,
        filename=f"{name}.mp4"
    )
    print(f"🎬 Downloaded → {filepath}")
    return filepath, name


def extract_3d_keypoints(video_path, dir_path =RAW_KEYPOINT_DIR, name ="Data"):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pose_rows = []
    image_rows = []

    pbar = tqdm(total=total_frames, desc="Extracting BlazePose 3D",
                ascii=True,          # unicode 막대 → ASCII 막대로 변경
                dynamic_ncols=False,  # 윈도우 콘솔 버그 방지,
                disable=True
                )
    frame_idx = 0
    fps = cap.get(cv2.CAP_PROP_FPS)
    pose_model = create_pose_model()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks and res.pose_landmarks:
            height, width = frame.shape[:2]
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,      # flip for unity-like coords
                    "z": lm.z,
                    "visibility": lm.visibility,
                })
                point = res.pose_landmarks.landmark[i]
                image_rows.append([
                    frame_idx, i,
                    point.x * width, point.y * height,
                    point.visibility,
                ])

        frame_idx += 1
        pbar.update(1)
    cap.release()
    pbar.close()
    pose_model.close()

    if not pose_rows:
        print(f"[경고] 사람을 찾지 못해 건너뜀: {video_path}")
        return

    detected = len(pose_rows) // 33
    print(f"{name}: 검출 {detected}/{frame_idx} 프레임 ({detected / max(frame_idx, 1):.0%})")
    
    df = pd.DataFrame(pose_rows)

    # extract local positions from pelvis


    out_path = f"{dir_path}/{name}.npz"
    np.savez(
        out_path,
        data=df.to_numpy(),
        image_landmarks=np.asarray(image_rows, dtype=np.float32),
        fps=fps,
    )
    print(f"Saved 3D keypoints -> {out_path}")

def extract_local(split="train"):
    src_root = os.path.join(RAW_VIDEO_DIR, split)
    out_root = RAW_KEYPOINT_DIR if split == "train" else RAW_TEST_DIR

    for class_name in sorted(os.listdir(src_root)):
        class_dir = os.path.join(src_root, class_name)
        if not os.path.isdir(class_dir):
            continue

        out_dir = os.path.join(out_root, class_name)
        os.makedirs(out_dir, exist_ok=True)

        for file_name in sorted(os.listdir(class_dir)):
            if not file_name.lower().endswith(".mp4"):
                continue

            name = os.path.splitext(file_name)[0]
            if os.path.exists(os.path.join(out_dir, f"{name}.npz")):
                print(f"이미 있음, 건너뜀: {class_name}/{name}.npz")
                continue

            extract_3d_keypoints(os.path.join(class_dir, file_name), out_dir, name)

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--youtube", action="store_true",
                        help="url_list의 유튜브 영상을 받아서 추출 (기본은 로컬 추출)")
    parser.add_argument("--split", default="train", choices=["train", "test"])
    args = parser.parse_args()

    if not args.youtube:
        extract_local(args.split)
        return
    
    # url_list=["https://youtube.com/shorts/fNvA0dU5fZM?si=FFBbj_IprAQ4S_fs",
    # "https://youtube.com/shorts/rCECyHdKGnA?si=CQ_qbTmh2p0k3oJ3",
    # "https://youtube.com/shorts/GX6Tl9KtQgE?si=hNApdx7ZNOY_U0su",
    # 'https://youtube.com/shorts/Xuzazm0VAik?si=2ugZmNk6XtKHCkxe',
    # "https://youtube.com/shorts/Z5IKezdRTKU?si=n7hRZHvkP2Z809hy",
    # "https://youtube.com/shorts/-XgnHvuScP8?si=yxnOz7JfpsjHnv7q"]
    # url_list = ["https://youtube.com/shorts/vl8sBA0oIYU?si=4qZn3gt-5u2hs2YY",
    #             "https://youtube.com/shorts/xXNFSn_GU7Y?si=xh9T-XFXJxbsSA5I",
    #             "https://youtube.com/shorts/cakv_6_PTBA?si=gqxtP8QKsfpJGsoY",
    #             "https://youtube.com/shorts/N62KmR7zN0A?si=vstkCnOmTsC60D1x",
    #             "https://youtube.com/shorts/3tvVRaFbKKE?si=afZR4ymGQJWGhvRQ"
    #             ]
    #url_list=["https://youtube.com/shorts/ogufY7Ak7dU?si=QnjmZOwAR0nAhRn-"]
    # url_list=["https://youtube.com/shorts/-5LhNSMBrEs?si=2QPPzJ2rRr5jDduz",
    #           "https://youtube.com/shorts/bT2iY8IjEU0?si=oeAC9nITvjEihN4N",
    #           "https://youtube.com/shorts/pILmKQe5V94?si=NxizuiMq1_wAk0oW"]
    # url_list=["https://youtube.com/shorts/636IhyuvN-4?si=mbA9cwv1UcDXlG-_",
    #           "https://youtube.com/shorts/4Ntle88WdKU?si=CaS2ZVKJzPsHAEHr",
    #           "https://youtube.com/shorts/p8eMhRdeX4g?si=Rn84gSdaR0aLualY",]
    url_list=["https://youtube.com/shorts/ATYX9LAbpdY?si=ZYhnxaaltSJROsCA"]
    for url in url_list:
        video_path, name = download_youtube(url)
        extract_3d_keypoints(video_path, RAW_KEYPOINT_DIR, name)
        # Optional : Diverse Types of Data
    
    
if __name__ == "__main__":
    main()
