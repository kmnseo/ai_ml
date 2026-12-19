from pathlib import Path
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from p2_create_dataset import squat_mask

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001

# TODO (Optional):
# Design a domain-specific model for your motion classification task.
class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=2):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)



class ActionCNN(nn.Module):
    """시간 방향으로 훑는 1D-CNN. 입력 (N, 30, 10)"""
    def __init__(self, input_size=30 * 10, num_classes=4):
        super().__init__()
        n_features = input_size // 30

        self.conv = nn.Sequential(
            nn.Conv1d(n_features, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU()
        )
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, num_classes))

    def forward(self, x):
        x = self.conv(x.transpose(1, 2))   # (N, 30, 10) -> (N, 10, 30) -> (N, 64, 30)
        x = x.max(dim=2).values            # 30프레임 중 가장 강한 반응만 남긴다
        return self.fc(x)


USE_CNN = "--mlp" not in sys.argv
MODEL_CLASS = ActionCNN if USE_CNN else ActionMLP
MODEL_FILE = "best_cnn.pth" if USE_CNN else "best_mlp.pth"



def make_folds(y, people, n_folds, seed):
    """같은 사람은 한 묶음에만, 클래스는 묶음마다 고르게 나눈다"""
    rng = np.random.default_rng(seed)
    fold_of = {}

    # 사람이 적은 클래스(무릎 모임)부터 나눠야 모든 묶음에 골고루 들어간다
    classes = sorted(np.unique(y), key=lambda c: len(set(people[y == c])))
    for c in classes:
        names = sorted(set(people[y == c]) - set(fold_of))
        rng.shuffle(names)
        for name in names:
            # 이 클래스의 사람이 가장 적은 묶음에 넣는다
            in_class = set(people[y == c])
            count = [sum(fold_of.get(p) == k for p in in_class) for k in range(n_folds)]
            total = [list(fold_of.values()).count(k) for k in range(n_folds)]
            fold_of[name] = min(range(n_folds), key=lambda k: (count[k], total[k]))

    return np.array([fold_of[p] for p in people])


def cross_validate(n_folds=5, seeds=(42, 43, 44)):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X = np.concatenate([np.load(DATA_DIR / "X_train.npy"), np.load(DATA_DIR / "X_val.npy")])
    y = np.concatenate([np.load(DATA_DIR / "y_train.npy"), np.load(DATA_DIR / "y_val.npy")])
    people = np.concatenate([np.load(DATA_DIR / "p_train.npy"), np.load(DATA_DIR / "p_val.npy")])

    with open(DATA_DIR / "labels.json", "r", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = sorted(labels, key=labels.get)
    num_classes = len(labels)

    print("Model:", MODEL_CLASS.__name__)
    print(f"Cross validation: {len(set(people))} people, {len(y)} windows, {n_folds} folds")
    accs = []
    clip_accs = []
    clips = np.array([f"{p}_{c}" for p, c in zip(people, y)])   # 사람 + 클래스 = 영상 하나
    seat_accs = []
    seat = np.zeros(len(y), dtype=bool)          # 앉은 동작이 들어 있는 창
    for c in np.unique(clips):
        seat[clips == c] = squat_mask(X[clips == c])
    cm = np.zeros((num_classes, num_classes), dtype=int)

    for seed in seeds:
        folds = make_folds(y, people, n_folds, seed)
        preds = np.zeros_like(y)
        probs = np.zeros((len(y), num_classes))

        for k in range(n_folds):
            train, val = folds != k, folds == k
            torch.manual_seed(seed)

            model = MODEL_CLASS(X.shape[1] * X.shape[2], num_classes).to(device)
            counts = np.bincount(y[train], minlength=num_classes)
            weights = counts.sum() / (num_classes * np.maximum(counts, 1))
            criterion = nn.CrossEntropyLoss(
                weight=torch.tensor(weights, dtype=torch.float32).to(device)
            )
            optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
            loader = DataLoader(
                TensorDataset(torch.tensor(X[train]), torch.tensor(y[train])),
                batch_size=BATCH_SIZE, shuffle=True
            )

            model.train()
            for _ in range(EPOCHS):
                for xb, yb in loader:
                    xb, yb = xb.to(device), yb.to(device)
                    optimizer.zero_grad()
                    criterion(model(xb), yb).backward()
                    optimizer.step()

            # 검증 점수로 에폭을 고르지 않고, 항상 마지막 에폭으로 평가한다
            model.eval()
            with torch.no_grad():
                probs[val] = torch.softmax(model(torch.tensor(X[val]).to(device)), dim=1).cpu().numpy()
                preds[val] = probs[val].argmax(axis=1)

            if seed == seeds[0]:
                print(f"  Fold {k + 1}: {(preds[val] == y[val]).mean():.2%} "
                      f"({len(set(people[val]))} people, {val.sum()} windows)")

        accs.append((preds == y).mean())
        np.add.at(cm, (y, preds), 1)
        # 영상 하나의 답은 모든 창의 확률 평균으로 정한다 (p4와 같은 방법)
        clip_accs.append(np.mean([probs[clips == c].mean(axis=0).argmax() == y[clips == c][0]
                                  for c in np.unique(clips)]))
        seat_accs.append(np.mean([probs[seat & (clips == c)].mean(axis=0).argmax() == y[clips == c][0]
                                  for c in np.unique(clips)]))
        print(f"Seed {seed}: window {accs[-1]:.2%}, video {clip_accs[-1]:.2%}, seated {seat_accs[-1]:.2%}")

    print(f"\nCV accuracy: {np.mean(accs):.2%} (min {min(accs):.2%}, max {max(accs):.2%})")
    print(f"Video accuracy: {np.mean(clip_accs):.2%} (min {min(clip_accs):.2%}, max {max(clip_accs):.2%})")
    print(f"\nConfusion matrix (sum of {len(seeds)} seeds, rows = true, cols = predicted)")
    print(" " * 14 + "".join(f"{n[:12]:>14}" for n in class_names))
    for i, name in enumerate(class_names):
        print(f"{name[:12]:>14}" + "".join(f"{v:>14}" for v in cm[i])
              + f"   recall {cm[i, i] / cm[i].sum():.1%}")
        
def train_final():
    """영상 47개를 모두 써서 테스트에 사용할 최종 모델을 학습한다"""
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X = np.concatenate([np.load(DATA_DIR / "X_train.npy"), np.load(DATA_DIR / "X_val.npy")])
    y = np.concatenate([np.load(DATA_DIR / "y_train.npy"), np.load(DATA_DIR / "y_val.npy")])
    num_classes = int(y.max()) + 1

    model = MODEL_CLASS(X.shape[1] * X.shape[2], num_classes).to(device)
    counts = np.bincount(y, minlength=num_classes)
    weights = counts.sum() / (num_classes * counts)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32).to(device)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loader = DataLoader(
        TensorDataset(torch.tensor(X), torch.tensor(y)),
        batch_size=BATCH_SIZE, shuffle=True
    )

    model.train()
    for _ in range(EPOCHS):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()

    # 교차 검증과 똑같이 마지막 에폭의 모델을 저장한다
    path = MODEL_DIR / MODEL_FILE.replace("best", "final")
    torch.save(model.state_dict(), path)

    model.eval()
    with torch.no_grad():
        acc = (model(torch.tensor(X).to(device)).argmax(dim=1).cpu().numpy() == y).mean()
    print(f"\nFinal model: {MODEL_CLASS.__name__}, {len(y)} windows, {EPOCHS} epochs")
    print(f"Train accuracy: {acc:.2%}")
    print(f"Saved: {path.name}")



def main():
    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    # Load dataset
    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE
    )

    # Create MLP model
    # 클래스 이름과 개수는 p2가 만든 labels.json에서 읽는다
    with open(DATA_DIR / "labels.json", "r", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = sorted(labels, key=labels.get)
    num_classes = len(labels)

    # Create MLP model
    model = MODEL_CLASS(
        input_size=X_train.shape[1] * X_train.shape[2],   # 30 x 10 = 300
        num_classes=num_classes
    ).to(device)

    # 클래스별 창 수가 다르므로, 적은 클래스의 손실에 더 큰 가중치를 준다
    counts = np.bincount(y_train, minlength=num_classes)
    weights = counts.sum() / (num_classes * np.maximum(counts, 1))
    print("Train windows per class:", dict(zip(class_names, counts.tolist())))
    print("Class weights:", dict(zip(class_names, np.round(weights, 2).tolist())))

    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32).to(device)
    )
    
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_acc = -1.0
    best_epoch = 0
    
    for epoch in range(EPOCHS):

        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0

        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)

                logits = model(X)
                loss = criterion(logits, y)

                val_loss += loss.item() * len(y)
                val_correct += (
                    logits.argmax(dim=1) == y
                ).sum().item()

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)

        train_acc = train_correct / len(train_dataset)
        val_acc = val_correct / len(val_dataset)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Accuracy: {100 * train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {100 * val_acc:.2f}%"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1

            torch.save(
                model.state_dict(),
                MODEL_DIR / MODEL_FILE
            )

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_val_acc:.3f} (epoch {best_epoch})")

    # 가장 좋았던 모델로 검증 데이터 혼동 행렬 계산
    model.load_state_dict(
        torch.load(MODEL_DIR / MODEL_FILE, map_location=device, weights_only=True)
    )
    model.eval()
    with torch.no_grad():
        preds = torch.cat(
            [model(X.to(device)).argmax(dim=1).cpu() for X, _ in val_loader]
        ).numpy()

    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_val, preds):
        cm[t, p] += 1

    print("\nConfusion matrix (rows = true, cols = predicted)")
    print(" " * 14 + "".join(f"{n[:12]:>14}" for n in class_names))
    for i, name in enumerate(class_names):
        print(f"{name[:12]:>14}" + "".join(f"{v:>14}" for v in cm[i]))

    print("\nPer-class accuracy (recall)")
    for i, name in enumerate(class_names):
        total = cm[i].sum()
        print(f"  {name}: {cm[i, i]}/{total} = {cm[i, i] / max(total, 1):.3f}")


if __name__ == "__main__":
    import sys
    if "--cv" in sys.argv:
        cross_validate()
    else:
        main()
        train_final()