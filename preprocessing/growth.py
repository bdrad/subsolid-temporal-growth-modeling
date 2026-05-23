"""Compute volume doubling time and growth classification for nodule pairs.

Consolidates tracked-nodule outputs from match.py, merges with nodule
metadata, and produces a CSV of all pairwise comparisons with:
- Volume doubling time (VDT)
- Volume percent-change labels (growing / stable / shrinking)
- Diameter-based labels (Long/Short axis change)
- Aggressiveness flags

Only subsolid nodules (ground glass, partial solid) are retained.
"""

import ast
import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PATHS


def safe_vdt(vol1: float, vol2: float, days: float,
             min_days: int = 7, max_vdt_days: float = 5000) -> float:
    if pd.isna(vol1) or pd.isna(vol2) or pd.isna(days):
        return np.nan
    if vol1 <= 0 or vol2 <= 0 or days < min_days:
        return np.nan
    if vol1 == vol2:
        return np.inf
    ratio = vol2 / vol1
    if ratio <= 0 or ratio == 1:
        return np.nan
    vdt = days * np.log(2) / np.log(ratio)
    if np.isfinite(vdt) and (abs(vdt) < 20 or abs(vdt) > max_vdt_days):
        return np.nan
    return vdt


def classify_percent(curr: float, ref: float, tol: float = 0.25) -> str:
    if pd.isna(curr) or pd.isna(ref) or ref <= 0 or curr <= 0:
        return np.nan
    rel = (curr - ref) / ref
    if rel > tol:
        return "growing"
    if rel < -tol:
        return "shrinking"
    return "stable"


def classify_dimension(curr_dims, ref_dims, thresh: float = 1.5) -> str:
    curr = np.array(curr_dims, dtype=float)
    ref = np.array(ref_dims, dtype=float)
    valid = ~np.isnan(curr) & ~np.isnan(ref)
    if valid.sum() == 0:
        return np.nan
    diffs = curr[valid] - ref[valid]
    if np.any(diffs >= thresh):
        return "growing"
    if np.any(diffs <= -thresh):
        return "shrinking"
    return "stable"


def is_aggressive(vdt: float, threshold_days: int = 400) -> bool:
    if pd.isna(vdt) or not np.isfinite(vdt) or vdt <= 0:
        return False
    return vdt < threshold_days


def build_all_pairs(df: pd.DataFrame,
                    track_col="NoduleTrackID", date_col="StudyDate",
                    volume_col="sitk_volume_mm3", series_col="SeriesInstanceUID",
                    patient_col="PatientID", dimension_cols=("Long", "Short"),
                    min_days=0, max_vdt_days=np.inf, percent_tol=0.25,
                    dimension_thresh_mm=1.5, aggressive_vdt_days=400) -> pd.DataFrame:
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values([track_col, date_col]).reset_index(drop=True)

    rows = []
    for track_id, group in df.groupby(track_col, sort=False):
        group = group.sort_values(date_col).reset_index(drop=True)
        if len(group) < 2:
            continue
        baseline = group.iloc[0]

        for i, j in combinations(range(len(group)), 2):
            start, end = group.iloc[i], group.iloc[j]
            pair_days = (end[date_col] - start[date_col]).days
            bl_days = (end[date_col] - baseline[date_col]).days

            pair_vdt = safe_vdt(start[volume_col], end[volume_col], pair_days, min_days, max_vdt_days)
            bl_vdt = safe_vdt(baseline[volume_col], end[volume_col], bl_days, min_days, max_vdt_days)

            bl_dims = [baseline.get(c, np.nan) for c in dimension_cols]
            s_dims = [start.get(c, np.nan) for c in dimension_cols]
            e_dims = [end.get(c, np.nan) for c in dimension_cols]

            rows.append({
                "PatientID": start.get(patient_col),
                "NoduleTrackID": track_id,
                "Lobe": start.get("Lobe", np.nan),

                "baseline_SeriesInstanceUID": baseline[series_col],
                "baseline_StudyDate": baseline[date_col],
                "baseline_volume": baseline[volume_col],
                "baseline_Long": baseline.get("Long", np.nan),
                "baseline_Short": baseline.get("Short", np.nan),
                "baseline_mask_label": baseline.get("mask_label", np.nan),

                "pair_start_SeriesInstanceUID": start[series_col],
                "pair_start_StudyDate": start[date_col],
                "pair_start_volume": start[volume_col],
                "pair_start_Long": start.get("Long", np.nan),
                "pair_start_Short": start.get("Short", np.nan),
                "pair_start_mask_label": start.get("mask_label", np.nan),

                "pair_end_SeriesInstanceUID": end[series_col],
                "pair_end_StudyDate": end[date_col],
                "pair_end_volume": end[volume_col],
                "pair_end_Long": end.get("Long", np.nan),
                "pair_end_Short": end.get("Short", np.nan),
                "pair_end_mask_label": end.get("mask_label", np.nan),

                "days_pair": pair_days,
                "days_baseline_to_end": bl_days,
                "vdt_pair": pair_vdt,
                "vdt_baseline_to_end": bl_vdt,

                "growth_pair_percent": classify_percent(end[volume_col], start[volume_col], percent_tol),
                "growth_baseline_percent": classify_percent(end[volume_col], baseline[volume_col], percent_tol),
                "growth_pair_dimension": classify_dimension(e_dims, s_dims, dimension_thresh_mm),
                "growth_baseline_dimension": classify_dimension(e_dims, bl_dims, dimension_thresh_mm),

                "aggressive_vdt_pair": is_aggressive(pair_vdt, aggressive_vdt_days),
                "aggressive_vdt_baseline": is_aggressive(bl_vdt, aggressive_vdt_days),

                "pair_is_consecutive": (j == i + 1),
                "pair_label": f"T{i+1}:T{j+1}",
                "n_timepoints_in_track": len(group),
            })

    return pd.DataFrame(rows)


def main() -> None:
    tracked_dir = os.path.join(PATHS["registration_dir"], "perpt", "tracked")

    data = pd.concat(
        [pd.read_parquet(os.path.join(tracked_dir, f))
         for f in sorted(os.listdir(tracked_dir)) if f.endswith(".parquet")],
        ignore_index=True,
    )
    print(f"Loaded {len(data)} tracked observations.")

    annotations = pd.read_csv(PATHS["nodule_annotations_csv"], dtype={"PatientID": str})
    segmentations = pd.read_csv(PATHS["nodule_segmentations_csv"], dtype={"PatientID": str})
    segmentations = segmentations[segmentations["mask_label"] != -1]
    segmentations["segmentation"] = segmentations["segmentation"].apply(ast.literal_eval)
    segmentations["sitk_volume_mm3"] = segmentations["segmentation"].apply(lambda x: x["sitk_volume_mm3"])

    long_short = annotations[["FindingUID", "Long", "Short"]]
    meta = segmentations[
        ["AccessionNumber", "SeriesInstanceUID", "NoduleLabel", "mask_label",
         "FindingUID", "Width", "Height", "Depth", "Lobe", "NoduleTypeStr",
         "Volume", "sitk_volume_mm3"]
    ].merge(long_short, on="FindingUID", how="inner")

    full = data.merge(meta, how="inner",
                      left_on=["SeriesInstanceUID", "scan_label"],
                      right_on=["SeriesInstanceUID", "mask_label"])
    full["NoduleTrackID"] = full["PatientID"].astype(str) + "_" + full["track_id"].astype(str)

    subsolid_tracks = full[full["NoduleTypeStr"].isin(["ground glass", "Partial solid"])]["NoduleTrackID"].unique()
    full = full[full["NoduleTrackID"].isin(subsolid_tracks)].copy()
    full["StudyDate"] = pd.to_datetime(full["StudyDate"])

    print(f"Subsolid observations: {len(full)} across {len(subsolid_tracks)} tracks.")

    all_pairs = build_all_pairs(full)

    output_path = PATHS["nodule_pairs_csv"]
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    all_pairs.to_csv(output_path, index=False)
    print(f"Wrote {len(all_pairs)} pairs to {output_path}")


if __name__ == "__main__":
    main()
