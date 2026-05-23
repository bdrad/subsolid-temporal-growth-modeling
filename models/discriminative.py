"""Discriminative model: 3D ResNet binary growth classifier.

Predicts whether a subsolid lung nodule is growing based on a 64^3
CT crop, its binary mask, and the elapsed time between observations.

Architecture
------------
- Stem 3x3x3 convolution (2 -> 16 channels)
- 6 residual blocks with progressive downsampling (16 -> 32 -> 64 -> 128)
- Adaptive global average pooling
- Time-conditioned classification head (128 + 1 -> 64 -> 1)

Growth is defined as >= 1.5 mm increase in any measured axis (Long/Short).
"""

import os
import random
import sys

import numpy as np
import pandas as pd
import nibabel as nib
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PATHS

CROP_SIZE = (64, 64, 64)
TARGET_COL = "outcome"
TIME_COL = "days_pair_normalized"

BATCH_SIZE = 32
NUM_EPOCHS = 60
LR = 1e-4
WEIGHT_DECAY = 1e-4
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
NUM_WORKERS = 4
RANDOM_SEED = 42
MIN_DAYS = 29
PATIENCE = 10


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def read_crop(path: str) -> np.ndarray:
    if not isinstance(path, str) or not os.path.exists(path):
        raise FileNotFoundError(f"Crop not found: {path}")
    return nib.load(path).get_fdata().astype(np.float32)


def normalize_ct(ct: np.ndarray) -> np.ndarray:
    ct = np.nan_to_num(ct, nan=0.0, posinf=0.0, neginf=0.0)
    ct = np.clip(ct, -1000.0, 400.0)
    return ((ct + 1000.0) / 1400.0).astype(np.float32)


def augment_3d(x: np.ndarray, p_flip=0.5, p_noise=0.2, p_intensity=0.2) -> np.ndarray:
    x = x.copy()
    for axis in (1, 2, 3):
        if np.random.rand() < p_flip:
            x = np.flip(x, axis=axis).copy()
    if np.random.rand() < p_noise:
        x[0] += np.random.normal(0.0, 0.01, size=x[0].shape).astype(np.float32)
    if np.random.rand() < p_intensity:
        x[0] = x[0] * np.random.uniform(0.95, 1.05) + np.random.uniform(-0.02, 0.02)
    x[0] = np.clip(x[0], 0.0, 1.0)
    if x.shape[0] > 1:
        x[1] = (x[1] > 0.5).astype(np.float32)
    return x


class NoduleGrowthDataset(Dataset):
    def __init__(self, df: pd.DataFrame, augment: bool = False):
        self.df = df.reset_index(drop=True)
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        ct = normalize_ct(read_crop(row["ct_crop_path"]))
        mask = (read_crop(row["mask_crop_path"]) > 0.5).astype(np.float32)
        x = np.stack([ct, mask], axis=0)
        if self.augment:
            x = augment_3d(x)
        return (
            torch.from_numpy(x),
            torch.tensor(float(row[TIME_COL]), dtype=torch.float32),
            torch.tensor(float(row[TARGET_COL]), dtype=torch.float32),
        )


class ResidualBlock3D(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, dropout=0.15):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout3d(dropout)
        self.shortcut = (
            nn.Sequential(nn.Conv3d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm3d(out_ch))
            if stride != 1 or in_ch != out_ch else nn.Identity()
        )

    def forward(self, x):
        return self.relu(self.bn2(self.conv2(self.drop(self.relu(self.bn1(self.conv1(x)))))) + self.shortcut(x))


class ResNet3DClassifier(nn.Module):
    def __init__(self, in_channels=2):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv3d(in_channels, 16, 3, padding=1, bias=False), nn.BatchNorm3d(16), nn.ReLU(inplace=True))
        self.encoder = nn.Sequential(
            ResidualBlock3D(16, 16, stride=1, dropout=0.10),
            ResidualBlock3D(16, 32, stride=2, dropout=0.15),
            ResidualBlock3D(32, 32, stride=1, dropout=0.15),
            ResidualBlock3D(32, 64, stride=2, dropout=0.20),
            ResidualBlock3D(64, 64, stride=1, dropout=0.20),
            ResidualBlock3D(64, 128, stride=2, dropout=0.25),
            nn.AdaptiveAvgPool3d(1),
        )
        self.head = nn.Sequential(nn.Linear(129, 64), nn.ReLU(inplace=True), nn.Dropout(0.6), nn.Linear(64, 1))

    def forward(self, x, time):
        x = self.encoder(self.stem(x))
        x = torch.flatten(x, 1)
        return self.head(torch.cat([x, time.view(-1, 1)], dim=1)).squeeze(1)


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total = 0.0
    for x, t, y in tqdm(loader, desc="  train", leave=False):
        x, t, y = x.to(device), t.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x, t), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * x.size(0)
    return total / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total, probs, labels = 0.0, [], []
    for x, t, y in tqdm(loader, desc="  eval", leave=False):
        x, t, y = x.to(device), t.to(device), y.to(device)
        logits = model(x, t)
        total += criterion(logits, y).item() * x.size(0)
        probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())
        labels.extend(y.cpu().numpy().tolist())
    n = len(loader.dataset)
    p, l = np.array(probs), np.array(labels)
    acc = accuracy_score(l, (p >= 0.5).astype(int))
    auc = roc_auc_score(l, p) if len(np.unique(l)) == 2 else np.nan
    return total / n, auc, acc


def main() -> None:
    seed_everything(RANDOM_SEED)
    print(f"Device: {DEVICE}")

    df = pd.read_csv(PATHS["discriminative_pairs_csv"], dtype=str)
    df["pair_start_StudyDate"] = pd.to_datetime(df["pair_start_StudyDate"])
    df["pair_end_StudyDate"] = pd.to_datetime(df["pair_end_StudyDate"])
    df["days_pair"] = (df["pair_end_StudyDate"] - df["pair_start_StudyDate"]).dt.days
    df["days_pair"] = pd.to_numeric(df["days_pair"], errors="coerce")
    df[TARGET_COL] = (df["growth_pair_any_dimension"].str.lower().str.strip() == "growing").astype(np.float32)
    df = df.dropna(subset=["PatientID", "days_pair", TARGET_COL])
    df = df[df["days_pair"] > MIN_DAYS]
    df = df[df["crop_ok"].str.lower().isin(["true", "1", "yes"])]
    df["PatientID"] = df["PatientID"].astype(str)

    train_pids = set(pd.read_csv(PATHS["train_pids_csv"])["PatientID"].astype(str))
    val_pids = set(pd.read_csv(PATHS["val_pids_csv"])["PatientID"].astype(str))

    train_df = df[df["PatientID"].isin(train_pids)].copy()
    val_df = df[df["PatientID"].isin(val_pids)].copy()

    time_mean, time_std = train_df["days_pair"].mean(), train_df["days_pair"].std() or 1.0
    train_df[TIME_COL] = (train_df["days_pair"] - time_mean) / time_std
    val_df[TIME_COL] = (val_df["days_pair"] - time_mean) / time_std

    pos_weight = (len(train_df) - train_df[TARGET_COL].sum()) / max(train_df[TARGET_COL].sum(), 1.0)
    print(f"Train: {len(train_df)}  |  Val: {len(val_df)}  |  pos_weight: {pos_weight:.2f}")

    train_loader = DataLoader(NoduleGrowthDataset(train_df, augment=True), batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(NoduleGrowthDataset(val_df), batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    model = ResNet3DClassifier(in_channels=2).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-6)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=DEVICE))

    save_path = os.path.join(PATHS["model_output_dir"], "best_discriminative.pt")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    best_auc, no_improve = -np.inf, 0

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE)
        val_loss, val_auc, val_acc = evaluate(model, val_loader, criterion, DEVICE)
        scheduler.step(val_auc if not np.isnan(val_auc) else 0.0)

        print(f"Epoch {epoch:>3}/{NUM_EPOCHS}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  val_AUC={val_auc:.4f}  val_acc={val_acc:.4f}")

        if not np.isnan(val_auc) and val_auc > best_auc:
            best_auc = val_auc
            no_improve = 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "best_val_auc": best_auc,
                        "time_mean": time_mean, "time_std": time_std, "crop_size": CROP_SIZE, "pos_weight": pos_weight}, save_path)
        else:
            no_improve += 1

        if no_improve >= PATIENCE:
            print(f"Early stopping at epoch {epoch}.")
            break

    print(f"Best validation AUC: {best_auc:.4f}")


if __name__ == "__main__":
    main()
