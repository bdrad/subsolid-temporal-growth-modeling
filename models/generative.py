"""Generative model: 3D U-Net for future nodule mask prediction.

Given a baseline CT crop, its nodule mask, and the time elapsed to a
follow-up scan, predicts the binary nodule mask at the future timepoint.

Architecture
------------
- 3-level encoder–decoder with skip connections
- Time embedding (MLP) injected at the bottleneck via additive conditioning
- InstanceNorm + SiLU activations throughout
- Output: single-channel logit map (threshold at 0.5 for inference)

Loss: 0.2 * BCE + 1.0 * Dice + 0.2 * log-volume smooth-L1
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
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PATHS

CROP_SIZE = (64, 64, 64)
TIME_COL = "days_pair_normalized"

BATCH_SIZE = 8
NUM_EPOCHS = 100
LR = 1e-4
BASE_CH = 16
TIME_DIM = 64
DROPOUT = 0.10
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
NUM_WORKERS = 4
RANDOM_SEED = 42
MIN_DAYS = 29
PATIENCE = 20

W_BCE = 0.2
W_DICE = 1.0
W_VOL = 0.20


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_crop(path):
    if not isinstance(path, str) or not os.path.exists(path):
        raise FileNotFoundError(f"Crop not found: {path}")
    return nib.load(path).get_fdata().astype(np.float32)


def normalize_ct(ct):
    ct = np.clip(ct, -1000.0, 400.0)
    return ((ct + 1000.0) / 1400.0).astype(np.float32)


class FutureMaskDataset(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        ct = normalize_ct(read_crop(row["ct_crop_path"]))
        mask_start = (read_crop(row["mask_crop_path"]) > 0.5).astype(np.float32)
        mask_end = (read_crop(row["pair_end_mask_crop_path"]) > 0.5).astype(np.float32)

        t = float(row[TIME_COL])
        x = np.stack([ct, mask_start, np.full_like(ct, t)], axis=0)
        y = mask_end[np.newaxis]

        return {"x": torch.from_numpy(x), "y_mask": torch.from_numpy(y),
                "time": torch.tensor([t], dtype=torch.float32)}


class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim), nn.SiLU())

    def forward(self, t):
        return self.mlp(t)


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        layers = [nn.Conv3d(in_ch, out_ch, 3, padding=1), nn.InstanceNorm3d(out_ch), nn.SiLU(inplace=True)]
        if dropout > 0:
            layers.append(nn.Dropout3d(dropout))
        layers += [nn.Conv3d(out_ch, out_ch, 3, padding=1), nn.InstanceNorm3d(out_ch), nn.SiLU(inplace=True)]
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        self.conv = ConvBlock(in_ch, out_ch, dropout)
        self.pool = nn.MaxPool3d(2)

    def forward(self, x):
        skip = self.conv(x)
        return skip, self.pool(skip)


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, dropout=0.0):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = ConvBlock(out_ch + skip_ch, out_ch, dropout)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class FutureMaskUNet(nn.Module):
    def __init__(self, in_ch=3, base_ch=16, time_dim=64, dropout=0.0):
        super().__init__()
        self.time_embed = TimeEmbedding(time_dim)
        self.down1 = DownBlock(in_ch, base_ch, dropout)
        self.down2 = DownBlock(base_ch, base_ch * 2, dropout)
        self.down3 = DownBlock(base_ch * 2, base_ch * 4, dropout)
        self.bottleneck = ConvBlock(base_ch * 4, base_ch * 8, dropout)
        self.time_proj = nn.Linear(time_dim, base_ch * 8)
        self.up1 = UpBlock(base_ch * 8, base_ch * 4, base_ch * 4, dropout)
        self.up2 = UpBlock(base_ch * 4, base_ch * 2, base_ch * 2, dropout)
        self.up3 = UpBlock(base_ch * 2, base_ch, base_ch, dropout)
        self.head = nn.Conv3d(base_ch, 1, kernel_size=1)

    def forward(self, x, time):
        s1, x = self.down1(x)
        s2, x = self.down2(x)
        s3, x = self.down3(x)
        x = self.bottleneck(x)
        x = x + self.time_proj(self.time_embed(time)).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        x = self.up1(x, s3)
        x = self.up2(x, s2)
        x = self.up3(x, s1)
        return self.head(x)


def dice_loss(logits, target, eps=1e-6):
    p = torch.sigmoid(logits)
    num = 2.0 * (p * target).sum(dim=(1, 2, 3, 4))
    den = p.sum(dim=(1, 2, 3, 4)) + target.sum(dim=(1, 2, 3, 4)) + eps
    return 1.0 - (num / den).mean()


@torch.no_grad()
def dice_score(logits, target, eps=1e-6):
    pred = (torch.sigmoid(logits) > 0.5).float()
    num = 2.0 * (pred * target).sum(dim=(1, 2, 3, 4))
    den = pred.sum(dim=(1, 2, 3, 4)) + target.sum(dim=(1, 2, 3, 4)) + eps
    return (num / den).mean().item()


def combined_loss(logits, y_mask):
    bce = F.binary_cross_entropy_with_logits(logits, y_mask)
    dl = dice_loss(logits, y_mask)
    pred_vol = torch.sigmoid(logits).sum(dim=(1, 2, 3, 4))
    true_vol = y_mask.sum(dim=(1, 2, 3, 4))
    vl = F.smooth_l1_loss(torch.log1p(pred_vol), torch.log1p(true_vol))
    return W_BCE * bce + W_DICE * dl + W_VOL * vl


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total = 0.0
    for batch in tqdm(loader, desc="  train", leave=False):
        x, y, t = batch["x"].to(device), batch["y_mask"].to(device), batch["time"].to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = combined_loss(model(x, t), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * x.size(0)
    return total / len(loader.dataset)


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    total_loss, total_dice = 0.0, 0.0
    for batch in tqdm(loader, desc="  val", leave=False):
        x, y, t = batch["x"].to(device), batch["y_mask"].to(device), batch["time"].to(device)
        logits = model(x, t)
        total_loss += combined_loss(logits, y).item() * x.size(0)
        total_dice += dice_score(logits, y) * x.size(0)
    n = len(loader.dataset)
    return total_loss / n, total_dice / n


def main() -> None:
    seed_everything(RANDOM_SEED)
    print(f"Device: {DEVICE}")

    df = pd.read_csv(PATHS["generative_pairs_csv"], dtype=str)
    df["pair_start_StudyDate"] = pd.to_datetime(df["pair_start_StudyDate"])
    df["pair_end_StudyDate"] = pd.to_datetime(df["pair_end_StudyDate"])
    df["days_pair"] = (df["pair_end_StudyDate"] - df["pair_start_StudyDate"]).dt.days
    df["days_pair"] = pd.to_numeric(df["days_pair"], errors="coerce")
    df = df.dropna(subset=["PatientID", "days_pair"])
    df = df[df["days_pair"] > MIN_DAYS]
    df = df[df["crop_ok"].str.lower().isin(["true", "1", "yes"])]
    df = df[df["pair_end_crop_ok"].str.lower().isin(["true", "1", "yes"])]

    patients = df[["PatientID"]].drop_duplicates()
    train_pids, temp = train_test_split(patients["PatientID"], test_size=0.4, random_state=RANDOM_SEED)
    val_pids, _ = train_test_split(temp, test_size=0.5, random_state=RANDOM_SEED)

    train_df = df[df["PatientID"].isin(train_pids)].copy()
    val_df = df[df["PatientID"].isin(val_pids)].copy()

    time_mean, time_std = train_df["days_pair"].mean(), train_df["days_pair"].std() or 1.0
    train_df[TIME_COL] = (train_df["days_pair"] - time_mean) / time_std
    val_df[TIME_COL] = (val_df["days_pair"] - time_mean) / time_std

    print(f"Train: {len(train_df)}  |  Val: {len(val_df)}")

    train_loader = DataLoader(FutureMaskDataset(train_df), batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(FutureMaskDataset(val_df), batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    model = FutureMaskUNet(in_ch=3, base_ch=BASE_CH, time_dim=TIME_DIM, dropout=DROPOUT).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    save_path = os.path.join(PATHS["model_output_dir"], "best_generative.pt")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    best_dice, no_improve = -np.inf, 0

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, DEVICE)
        val_loss, val_dice = validate(model, val_loader, DEVICE)
        print(f"Epoch {epoch:>3}/{NUM_EPOCHS}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  val_dice={val_dice:.4f}")

        if val_dice > best_dice:
            best_dice = val_dice
            no_improve = 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "best_val_dice": best_dice,
                        "time_mean": time_mean, "time_std": time_std, "crop_size": CROP_SIZE,
                        "base_ch": BASE_CH, "time_dim": TIME_DIM, "dropout": DROPOUT}, save_path)
        else:
            no_improve += 1

        if no_improve >= PATIENCE:
            print(f"Early stopping at epoch {epoch}.")
            break

    print(f"Best validation Dice: {best_dice:.4f}")


if __name__ == "__main__":
    main()
