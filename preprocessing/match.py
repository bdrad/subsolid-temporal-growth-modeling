"""Register sequential CT scans and match nodules across timepoints.

For each patient with multiple longitudinal scans:
1. Order scans chronologically.
2. Perform SyN deformable registration (ANTs) between consecutive pairs.
3. Warp the moving nodule mask into fixed-scan space.
4. Match nodules via intersection-over-minimum (IoM >= 0.35).
5. Assign persistent track IDs to nodules observed across timepoints.

Designed for parallel execution: the patient list is split into N shards
(default 8). Pass --split to select a shard.
"""

import argparse
import gc
import os
import sys
from datetime import datetime

import ants
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PATHS

IOM_THRESHOLD = 0.35
NUM_SPLITS = 8


def get_nifti_path(row, nifti_base: str) -> dict:
    prefix = os.path.join(
        nifti_base, str(row["PatientID"]),
        f"{row['PatientID']}__{row['ScanNumber']}__{row['StudyDate']}__{row['Series']}",
    )
    return {"img": prefix + ".nii.gz", "mask": prefix + "__mask.nii.gz", "nodules": prefix + "__nodules.nii.gz"}


def scan_pairings(pid: str, seg_df: pd.DataFrame) -> list:
    df = seg_df[seg_df["PatientID"] == pid].drop_duplicates(subset="StudyDate").sort_values("StudyDate")
    uids = df["SeriesInstanceUID"].tolist()
    return list(zip(uids[:-1], uids[1:]))


def load_scan(series_uid, seg_df, scan_df, nifti_base):
    df = seg_df[seg_df["SeriesInstanceUID"] == series_uid]
    row = scan_df[scan_df["SeriesInstanceUID"] == series_uid].iloc[0]
    paths = get_nifti_path(row, nifti_base)
    img = ants.image_read(paths["img"])
    mask = ants.image_read(paths["mask"])
    nodules = ants.image_read(paths["nodules"])
    nodules.set_origin(img.origin)
    return {"series_uid": series_uid, "df": df, "img": img, "mask": mask, "nodules": nodules}


def register_pair(s1, s2):
    result = ants.registration(s1["img"] * s1["mask"], s2["img"] * s2["mask"], type_of_transform="SyN")
    return ants.apply_transforms(
        fixed=s1["nodules"], moving=s2["nodules"],
        transformlist=result["fwdtransforms"], interpolator="nearestNeighbor",
    )


def match_nodules(arr1: np.ndarray, arr2: np.ndarray) -> pd.DataFrame:
    overlap = (arr1 > 0) & (arr2 > 0)
    if not overlap.any():
        return None

    a, b = arr1[overlap].astype(np.int64), arr2[overlap].astype(np.int64)
    max_b = int(b.max()) + 1
    pair_keys, inters = np.unique(a * max_b + b, return_counts=True)

    fv = np.bincount(arr1[arr1 > 0].astype(np.int64))
    mv = np.bincount(arr2[arr2 > 0].astype(np.int64))

    rows = []
    for fl, ml, inter in zip(pair_keys // max_b, pair_keys % max_b, inters):
        f_vol = int(fv[fl]) if fl < len(fv) else 0
        m_vol = int(mv[ml]) if ml < len(mv) else 0
        iom = inter / min(f_vol, m_vol) if min(f_vol, m_vol) > 0 else 0.0
        if iom >= IOM_THRESHOLD:
            rows.append({"fixed_label": int(fl), "moving_label": int(ml),
                         "intersection": int(inter), "fixed_vox": f_vol, "moving_vox": m_vol,
                         "iom": iom, "iou": inter / (f_vol + m_vol - inter) if (f_vol + m_vol - inter) > 0 else 0.0})

    if not rows:
        return None

    df = pd.DataFrame(rows).sort_values(["iom", "intersection"], ascending=[False, False])
    used_f, used_m, final = set(), set(), []
    for r in df.itertuples(index=False):
        if r.fixed_label not in used_f and r.moving_label not in used_m:
            used_f.add(r.fixed_label); used_m.add(r.moving_label)
            final.append(r._asdict())
    return pd.DataFrame(final)


def init_tracks(pid, uid, date, labels, next_id):
    rows, mapping = [], {}
    for lbl in labels:
        mapping[int(lbl)] = next_id
        rows.append({"PatientID": pid, "SeriesInstanceUID": uid, "StudyDate": date,
                     "scan_label": int(lbl), "track_id": next_id, "matched_from_prev": False, "is_new_in_scan": True})
        next_id += 1
    return pd.DataFrame(rows), mapping, next_id


def propagate_tracks(pid, uid, date, labels, matches, prev_map, next_id):
    rows, curr_map, matched = [], {}, set()
    if matches is not None and len(matches) > 0:
        for r in matches.itertuples(index=False):
            fl, ml = int(r.fixed_label), int(r.moving_label)
            if fl not in prev_map:
                continue
            tid = prev_map[fl]
            curr_map[ml] = tid; matched.add(ml)
            rows.append({"PatientID": pid, "SeriesInstanceUID": uid, "StudyDate": date,
                         "scan_label": ml, "track_id": tid, "matched_from_prev": True,
                         "is_new_in_scan": False, "iom": float(r.iom), "iou": float(r.iou), "intersection": int(r.intersection)})
    for lbl in labels:
        lbl = int(lbl)
        if lbl in matched:
            continue
        curr_map[lbl] = next_id
        rows.append({"PatientID": pid, "SeriesInstanceUID": uid, "StudyDate": date,
                     "scan_label": lbl, "track_id": next_id, "matched_from_prev": False, "is_new_in_scan": True})
        next_id += 1
    return pd.DataFrame(rows), curr_map, next_id


def free_scan(scan):
    if scan:
        for k in ("img", "mask", "nodules", "df"):
            scan.pop(k, None)
        gc.collect()


def process_patient(pid, seg_df, scan_df, nifti_base, out_dir):
    pairings = scan_pairings(pid, seg_df)
    if not pairings:
        return

    results, all_matches, errors = [], [], []
    next_id, prev_scan, prev_uid, prev_map, initialized = 1, None, None, None, False

    for uid1, uid2 in pairings:
        try:
            s1 = prev_scan if (prev_uid == uid1 and prev_scan) else load_scan(uid1, seg_df, scan_df, nifti_base)
            s2 = load_scan(uid2, seg_df, scan_df, nifti_base)
            warped = register_pair(s1, s2)

            arr1, arr2 = s1["nodules"].numpy().astype(np.int32), warped.numpy().astype(np.int32)
            l1, l2 = np.unique(arr1[arr1 != 0]), np.unique(arr2[arr2 != 0])
            matches = match_nodules(arr1, arr2)

            if not initialized:
                first_df, prev_map, next_id = init_tracks(pid, uid1, s1["df"]["StudyDate"].iloc[0], l1, next_id)
                results.append(first_df)
                initialized = True

            if matches is not None and len(matches) > 0:
                m = matches.copy(); m["PatientID"] = pid; m["fixed_series"] = uid1; m["moving_series"] = uid2
                all_matches.append(m)

            curr_df, curr_map, next_id = propagate_tracks(pid, uid2, s2["df"]["StudyDate"].iloc[0], l2, matches, prev_map, next_id)
            results.append(curr_df)

            if prev_uid != uid1: free_scan(prev_scan)
            prev_scan, prev_uid, prev_map = s2, uid2, curr_map

        except Exception as exc:
            errors.append({"PatientID": pid, "fixed_series": uid1, "moving_series": uid2, "error": str(exc)})
            free_scan(prev_scan); prev_scan, prev_uid, prev_map = None, None, None
        gc.collect()

    free_scan(prev_scan)

    for sub in ("perpt/tracked", "perpt/matches", "perpt/errors"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)

    if results:
        pd.concat(results, ignore_index=True).to_parquet(os.path.join(out_dir, f"perpt/tracked/tracked_pid_{pid}.parquet"), index=False)
    if all_matches:
        pd.concat(all_matches, ignore_index=True).to_parquet(os.path.join(out_dir, f"perpt/matches/matches_pid_{pid}.parquet"), index=False)
    if errors:
        pd.DataFrame(errors).to_parquet(os.path.join(out_dir, f"perpt/errors/errors_pid_{pid}.parquet"), index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=int, required=True)
    args = parser.parse_args()
    if not 0 <= args.split < NUM_SPLITS:
        sys.exit(f"--split must be in [0, {NUM_SPLITS - 1}]")

    seg_df = pd.read_csv(PATHS["nodule_segmentations_csv"], dtype=str)
    scan_df = pd.read_csv(PATHS["scan_metadata_csv"], dtype=str)
    nifti_base = PATHS["nifti_dir"]
    out_dir = PATHS["registration_dir"]

    all_pids = np.sort(seg_df["PatientID"].dropna().unique())
    split_pids = np.array_split(all_pids, NUM_SPLITS)[args.split]

    print(f"[{datetime.now()}] Split {args.split}: {len(split_pids)} patients.")
    for pid in tqdm(split_pids, desc="Patients"):
        process_patient(pid, seg_df, scan_df, nifti_base, out_dir)
    print(f"[{datetime.now()}] Finished.")


if __name__ == "__main__":
    main()
