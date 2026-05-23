"""Pre-extract 3D crops for model training.

For each nodule pair, extracts a 64x64x64 voxel crop (CT + binary mask)
centered on the nodule centroid. Saved as NIfTI files for fast data
loading during training.

Supports multiprocessing and skips crops that already exist on disk.
"""

import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PATHS

CROP = 64
CROP_SIZE = (CROP, CROP, CROP)
MAX_WORKERS = 8

SERIES_COL = "pair_end_SeriesInstanceUID"
MASK_LABEL_COL = "pair_end_mask_label"
PAIR_SIDE = "pair_end"


def clean_filename(x: str) -> str:
    return str(x).replace("/", "-").replace(" ", "")


def build_nifti_lookup(scan_df: pd.DataFrame, nifti_base: str) -> dict:
    lookup = {}
    for _, row in scan_df.iterrows():
        uid = str(row["SeriesInstanceUID"])
        prefix = os.path.join(
            nifti_base, str(row["PatientID"]),
            f"{row['PatientID']}__{row['ScanNumber']}__{row['StudyDate']}__{row['Series']}",
        )
        lookup[uid] = {"img": prefix + ".nii.gz", "nodules": prefix + "__nodules.nii.gz"}
    return lookup


def clip_and_normalize(ct: np.ndarray) -> np.ndarray:
    ct = np.clip(ct, -1000.0, 400.0)
    return ((ct + 1000.0) / 1400.0).astype(np.float32)


def get_center(mask: np.ndarray):
    coords = np.argwhere(mask > 0)
    return tuple(coords.mean(axis=0).astype(int)) if len(coords) > 0 else None


def crop_around_center(volume: np.ndarray, center: tuple, size: tuple) -> np.ndarray:
    zc, yc, xc = center
    dz, dy, dx = size
    z1, y1, x1 = zc - dz // 2, yc - dy // 2, xc - dx // 2

    out = np.zeros(size, dtype=volume.dtype)
    sz1, sy1, sx1 = max(z1, 0), max(y1, 0), max(x1, 0)
    sz2, sy2, sx2 = min(z1 + dz, volume.shape[0]), min(y1 + dy, volume.shape[1]), min(x1 + dx, volume.shape[2])
    dz1, dy1, dx1 = sz1 - z1, sy1 - y1, sx1 - x1
    out[dz1:dz1 + sz2 - sz1, dy1:dy1 + sy2 - sy1, dx1:dx1 + sx2 - sx1] = volume[sz1:sz2, sy1:sy2, sx1:sx2]
    return out


def expected_paths(row_dict: dict, out_dir: Path) -> tuple:
    base = (f"{PAIR_SIDE}_pid_{clean_filename(row_dict['PatientID'])}"
            f"_track_{clean_filename(row_dict['NoduleTrackID'])}"
            f"_series_{clean_filename(row_dict[SERIES_COL])}"
            f"_label_{int(row_dict[MASK_LABEL_COL])}")
    return out_dir / f"{base}_ct.nii.gz", out_dir / f"{base}_mask.nii.gz"


def process_row(args: tuple) -> dict:
    idx, row_dict, lookup, out_dir = args
    try:
        ct_out, mask_out = expected_paths(row_dict, out_dir)
        if ct_out.exists() and mask_out.exists():
            return {"status": "skipped"}

        uid = str(row_dict[SERIES_COL])
        label = int(row_dict[MASK_LABEL_COL])
        if uid not in lookup:
            raise ValueError(f"Series not in metadata: {uid}")

        paths = lookup[uid]
        nii = nib.load(paths["img"])
        ct, affine = nii.get_fdata(), nii.affine
        nodules = nib.load(paths["nodules"]).get_fdata()

        bin_mask = (nodules == label).astype(np.uint8)
        center = get_center(bin_mask)
        if center is None:
            raise ValueError(f"No voxels for label {label}")

        ct_crop = crop_around_center(clip_and_normalize(ct), center, CROP_SIZE)
        mask_crop = crop_around_center(bin_mask, center, CROP_SIZE)

        nib.save(nib.Nifti1Image(ct_crop, affine), str(ct_out))
        nib.save(nib.Nifti1Image(mask_crop, affine), str(mask_out))
        return {"status": "created"}

    except Exception as e:
        return {"status": "failed", "error": str(e)}


def main() -> None:
    out_dir = Path(PATHS["crop_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(PATHS["discriminative_pairs_csv"])
    scan_df = pd.read_csv(PATHS["scan_metadata_csv"], dtype=str)
    lookup = build_nifti_lookup(scan_df, PATHS["nifti_dir"])

    tasks = [(i, row.to_dict(), lookup, out_dir) for i, row in df.iterrows()]

    created, skipped, failed = 0, 0, 0
    errors = []

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=MAX_WORKERS, mp_context=ctx) as ex:
        for result in tqdm(
            (f.result() for f in as_completed([ex.submit(process_row, t) for t in tasks])),
            total=len(tasks), desc="Crops",
        ):
            if result["status"] == "created": created += 1
            elif result["status"] == "skipped": skipped += 1
            else: failed += 1; errors.append(result)

    print(f"Done. Created: {created}, Skipped: {skipped}, Failed: {failed}")
    if errors:
        err_path = out_dir / "crop_errors.csv"
        pd.DataFrame(errors).to_csv(err_path, index=False)
        print(f"Error log: {err_path}")


if __name__ == "__main__":
    main()
