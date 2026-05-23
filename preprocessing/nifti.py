"""Convert source images and nodule masks to NIfTI format.

Reads the scan metadata CSV and writes paired NIfTI files into per-patient
directories. The input images may originate from any detection or
segmentation algorithm — the only requirement is the column schema
specified in paths.yaml.

Output naming convention:
    <nifti_dir>/<PID>/<PID>__<ScanNumber>__<StudyDate>__<Series>.nii.gz
    <nifti_dir>/<PID>/<PID>__<ScanNumber>__<StudyDate>__<Series>__nodules.nii.gz
"""

import csv
import os
import sys
from datetime import datetime

import pandas as pd
import SimpleITK as sitk
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PATHS


def main() -> None:
    nifti_dir = PATHS["nifti_dir"]
    log_path = os.path.join(nifti_dir, "conversion_errors.csv")

    df = pd.read_csv(PATHS["scan_metadata_csv"], dtype={"PatientID": str})
    unique_pids = df["PatientID"].unique()

    success, fail = 0, 0
    print(f"[{datetime.now()}] Converting {len(unique_pids)} patients to NIfTI.")

    for pid in tqdm(unique_pids, desc="Patients"):
        try:
            patient_dir = os.path.join(nifti_dir, str(pid))
            os.makedirs(patient_dir, exist_ok=True)

            for _, row in df[df["PatientID"] == pid].iterrows():
                prefix = os.path.join(
                    patient_dir,
                    f"{pid}__{row['ScanNumber']}__{row['StudyDate']}__{row['Series']}",
                )
                sitk.WriteImage(sitk.ReadImage(row["imagePath"]), prefix + ".nii.gz")
                sitk.WriteImage(sitk.ReadImage(row["maskPath"]), prefix + "__nodules.nii.gz")
                success += 1

        except Exception as e:
            fail += 1
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([datetime.now(), str(pid), str(e)])

    print(f"[{datetime.now()}] Done. {success} converted, {fail} errors.")


if __name__ == "__main__":
    main()
