"""Generate binary lung-field masks from NIfTI CT volumes.

Uses threshold-based body silhouette extraction and morphological cleanup
to produce a binary lung mask for each scan. Output is saved alongside
the source image with suffix __mask.nii.gz.
"""

import csv
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage as ndi
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PATHS


def generate_lung_mask(nifti_img_path: str) -> sitk.Image:
    img = sitk.ReadImage(nifti_img_path)
    arr = sitk.GetArrayFromImage(img)

    body = arr > 800
    body_filled = np.zeros_like(body, dtype=bool)
    for z in range(body.shape[0]):
        body_filled[z] = ndi.binary_fill_holes(body[z])
    body_filled = ndi.binary_closing(body_filled, iterations=3)

    internal_air = (arr < 500) & body_filled
    labeled, n = ndi.label(internal_air)
    sizes = ndi.sum(internal_air, labeled, index=np.arange(1, n + 1))

    lung_mask = np.zeros_like(internal_air, dtype=bool)
    if len(sizes) > 0:
        for k in np.argsort(sizes)[-2:] + 1:
            lung_mask |= (labeled == k)

    lung_mask = ndi.binary_opening(lung_mask, iterations=1)
    lung_mask = ndi.binary_closing(lung_mask, iterations=2)

    out = sitk.GetImageFromArray(lung_mask.astype(np.uint8))
    out.CopyInformation(img)
    return out


def main() -> None:
    nifti_dir = PATHS["nifti_dir"]
    log_path = os.path.join(nifti_dir, "lung_mask_errors.csv")

    df = pd.read_csv(PATHS["scan_metadata_csv"], dtype={"PatientID": str})
    unique_pids = df["PatientID"].unique()

    success, fail = 0, 0
    print(f"[{datetime.now()}] Generating lung masks for {len(unique_pids)} patients.")

    for pid in tqdm(unique_pids, desc="Patients"):
        try:
            for _, row in df[df["PatientID"] == pid].iterrows():
                prefix = os.path.join(
                    nifti_dir, str(pid),
                    f"{pid}__{row['ScanNumber']}__{row['StudyDate']}__{row['Series']}",
                )
                mask = generate_lung_mask(prefix + ".nii.gz")
                sitk.WriteImage(mask, prefix + "__mask.nii.gz")
                success += 1
        except Exception as e:
            fail += 1
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([datetime.now(), str(pid), str(e)])

    print(f"[{datetime.now()}] Done. {success} masks, {fail} errors.")


if __name__ == "__main__":
    main()
