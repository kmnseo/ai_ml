
from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "raw_keypoints"
OUTPUT_DIR = ROOT / "data" / "dataset"

SEQ_LENGTH = 30
TARGET_FPS = 30      # 모든 영상을 1초 30프레임으로 맞춘다
STRIDE = 15
VAL_RATIO = 0.2
SEED = 42

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_raw_keypoints(path, target_fps=TARGET_FPS):
    if path.suffix == ".npy":
        # Processed keypoints: (T, 33, 3)
        motion = np.load(path)

        if motion.ndim == 3 and motion.shape[1:] == (33, 3):
            return motion

        raise ValueError(f"Invalid processed data shape: {motion.shape}")

    elif path.suffix == ".npz":
        # Raw keypoints: (T * 33, 6)
        file = np.load(path, allow_pickle=True)
        data = file["data"]
        fps = float(file["fps"])

        df = pd.DataFrame(
            data,
            columns=["frame", "landmark", "x", "y", "z", "visibility"]
        )

        pts_seq = []

        for _, group in df.groupby("frame"):
            group = group.sort_values("landmark")
            pts = group[["x", "y", "z"]].values
            pts_seq.append(pts)

        motion = np.array(pts_seq)

        # p1은 사람을 못 찾은 프레임을 저장하지 않으므로, 빠진 프레임을 앞뒤로 직선 보간한다
        frames = np.sort(df["frame"].unique()).astype(int)
        missing = frames[-1] - frames[0] + 1 - len(frames)
        if missing:
            print(f"  보간: {path.name} 빠진 프레임 {missing}개")

        # 30fps 간격의 시점마다 관절 위치를 구한다 (24fps 영상이면 0.8프레임 간격)
        step = fps / target_fps if target_fps else 1
        full = np.arange(frames[0], frames[-1] + 1e-6, step)

        if missing or step != 1:
            filled = np.empty((len(full), 33, 3))
            for j in range(33):
                for a in range(3):
                    filled[:, j, a] = np.interp(full, frames, motion[:, j, a])
            motion = filled

        return motion

def angle_features(motion):
    """
    motion: (T, 33, 3) world 좌표 (p1에서 y를 뒤집어 위쪽이 +)
    return: (T, 10) 프레임별 자세 특징
    """
    up = np.array([0.0, 1.0, 0.0])

    def angle(a, b):
        cos = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-8)
        return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))

    hip_c = motion[:, [23, 24]].mean(1)       # 골반 중심
    sh_c = motion[:, [11, 12]].mean(1)        # 어깨 중심

    feats, tibias = [], []
    for hip, knee, ankle in ((23, 25, 27), (24, 26, 28)):   # 왼다리, 오른다리
        H, K, A = motion[:, hip], motion[:, knee], motion[:, ankle]
        feats.append(angle(H - K, A - K))     # 무릎 각도
        feats.append(angle(K - H, -up))       # 허벅지 기울기 (서면 0, 수평이면 90) -> 얕은 스쿼트
        tib = angle(K - A, up)                # 정강이 기울기
        feats.append(tib)
        tibias.append(tib)

    trunk = angle(sh_c - hip_c, up)           # 상체 기울기
    feats.append(trunk)
    feats.append(trunk - (tibias[0] + tibias[1]) / 2)   # 상체 - 정강이 -> 상체 숙임

    knee_w = np.linalg.norm((motion[:, 25] - motion[:, 26])[:, [0, 2]], axis=-1)
    ankle_w = np.linalg.norm((motion[:, 27] - motion[:, 28])[:, [0, 2]], axis=-1)
    feats.append(knee_w / (ankle_w + 1e-6))   # 무릎/발목 간격 비 -> 무릎 모임

    leg = (np.linalg.norm(motion[:, 23] - motion[:, 25], axis=-1)
           + np.linalg.norm(motion[:, 25] - motion[:, 27], axis=-1))
    feats.append((hip_c[:, 1] - motion[:, [27, 28], 1].mean(1)) / (leg + 1e-6))  # 다리 길이 대비 엉덩이 높이 -> 깊이

    f = np.stack(feats, axis=-1)
    f[:, :8] /= 180.0                         # 각도 8개를 0~1 범위로 맞춤
    return f.astype(np.float32)

def create_sequences(motion):
    """
    motion: (T, 33, 3)
    return: (N, SEQ_LENGTH, 99)
    """
    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"Invalid motion shape: {motion.shape}")

    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or Inf")

    feats = angle_features(motion)            # (T, 10)
    sequences = []

    for start in range(0, len(feats) - SEQ_LENGTH + 1, STRIDE):
        sequences.append(feats[start:start + SEQ_LENGTH])   # (30, 10)

    return sequences

def squat_mask(sequences):
    """앉은 동작이 들어 있는 창만 True. 영상마다 가장 깊은 창을 기준으로 정한다"""
    seqs = np.asarray(sequences)
    thigh = seqs[:, :, [1, 4]].mean(axis=2)          # 허벅지 기울기 (서면 0, 수평이면 0.5)
    low, high = thigh.min(), thigh.max()
    return thigh.max(axis=1) >= low + 0.6 * (high - low)

def person_id(path):
    """파일 이름 앞부분이 사람(영상) ID: P10_r4_side -> P10, Y08_q1 -> Y08"""
    return path.stem.split("_")[0]


def choose_val_people(class_paths, rng):
    """
    클래스마다 사람 단위로 VAL_RATIO만큼 검증용 사람을 고른다.
    한 사람이 여러 클래스에 있으면(Y08, Y09) 모든 클래스에서 같은 쪽에 둔다.
    """
    val_people = set()

    for class_name, paths in class_paths.items():
        people = sorted({person_id(p) for p in paths})

        if len(people) < 2:
            raise ValueError(f"{class_name}: 사람이 2명 이상 필요합니다.")

        already = [p for p in people if p in val_people]
        rng.shuffle(people)

        n_val = max(1, round(len(people) * VAL_RATIO))
        n_val = min(n_val, len(people) - 1)

        # 다른 클래스에서 이미 검증용으로 뽑힌 사람도 개수에 포함
        for person in people:
            if len(already) >= n_val:
                break
            if person not in already:
                already.append(person)

        val_people.update(already)

    return val_people


def build_dataset():
    rng = np.random.default_rng(SEED)

    class_dirs = sorted(
        p for p in INPUT_DIR.iterdir() if p.is_dir()
    )

    if not class_dirs:
        raise RuntimeError(f"No class folders found: {INPUT_DIR}")

    labels = {
        class_dir.name: i
        for i, class_dir in enumerate(class_dirs)
    }

    X_train, y_train = [], []
    X_val, y_val = [], []
    p_train, p_val = [], []  #창마다 사람 ID

    class_paths = {
        class_dir.name: sorted(list(class_dir.glob("*.npz")) +
                               list(class_dir.glob("*.npy")))
        for class_dir in class_dirs
    }
    val_people = {"P01", "Y01", "Y08", "Y09"}   # 이전 실험과 같은 4명으로 고정
    print("Val people:", sorted(val_people))

    for class_dir in class_dirs:
        label = labels[class_dir.name]
        paths = class_paths[class_dir.name]

        train_paths = [p for p in paths if person_id(p) not in val_people]
        val_paths = [p for p in paths if person_id(p) in val_people]

        print(f"\nClass: {class_dir.name}")
        print(f"  Train videos: {len(train_paths)}")
        print(f"  Val videos:   {len(val_paths)} {[p.stem for p in val_paths]}")
        n_before = (len(X_train), len(X_val))

        for split, selected_paths in [
            ("train", train_paths),
            ("val", val_paths),
        ]:
            for path in selected_paths:
                motion = load_raw_keypoints(path)
                
                # TODO (Optional):
                # 1. Design custom input features from motion data
                #    (e.g., joint angles, distances, or velocities).
                #
                # 2. Generate labels directly from motion data
                #    instead of using folder names.
                
                sequences = create_sequences(motion)

                if not sequences:
                    print(f"  Skipped (too short): {path.name}")
                    continue
                
                # 서 있기만 한 창은 클래스를 구분할 수 없으므로 뺀다
                # sequences = [s for s, keep in zip(sequences, squat_mask(sequences)) if keep]

                if split == "train":
                    X_train.extend(sequences)
                    y_train.extend([label] * len(sequences))
                    p_train.extend([person_id(path)] * len(sequences))
                else:
                    X_val.extend(sequences)
                    y_val.extend([label] * len(sequences))
                    p_val.extend([person_id(path)] * len(sequences))
                    
        print(f"  Train windows: {len(X_train) - n_before[0]}")
        print(f"  Val windows:   {len(X_val) - n_before[1]}")
        
    if not X_train or not X_val:
        raise RuntimeError(
            "No valid training or validation sequences were created."
        )

    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int64)
    y_val = np.asarray(y_val, dtype=np.int64)

    np.save(OUTPUT_DIR / "X_train.npy", X_train)
    np.save(OUTPUT_DIR / "y_train.npy", y_train)
    np.save(OUTPUT_DIR / "X_val.npy", X_val)
    np.save(OUTPUT_DIR / "y_val.npy", y_val)
    np.save(OUTPUT_DIR / "p_train.npy", np.array(p_train))
    np.save(OUTPUT_DIR / "p_val.npy", np.array(p_val))

    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)

    print("\nDataset created successfully!")
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_val:  ", X_val.shape)
    print("y_val:  ", y_val.shape)
    print("Labels: ", labels)


if __name__ == "__main__":
    build_dataset()
