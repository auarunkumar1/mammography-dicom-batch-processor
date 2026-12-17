#!/usr/bin/env python3
"""
Batch DICOM Mammography Processor (v5) - Chunked / Keep-Flagged-Only
====================================================================

WHAT'S NEW IN V5 (vs v4):
-------------------------
1. Designed for UNORGANIZED flat input folders (all DICOMs dumped in one folder,
   no per-patient subfolders). Uses v4's metadata auto-segregation engine.
2. Chunked processing: DICOMs are processed in batches of ~100 images at a time
   (studies are never split across batches).
3. Keep-only-flagged: after each batch, output folders/images of non-flagged
   patients (<5% malignancy risk) are DELETED. Only flagged patients' images
   and reports are retained.
4. Source cleanup: the raw input DICOM files of each successfully processed
   study are deleted after that study's batch completes (pass --keep-dicom to
   disable). Files from other batches and studies that errored are never touched.
5. Reports: flagged-patient PDFs (per-batch + consolidated), a per-batch Excel,
   and a final consolidated Excel + summary PDF for the whole run.

CHANGELOG:
----------
v5.0:
  - New chunked, keep-flagged-only processor for flat / non-folder-specific
    input folders (all studies auto-segregated from DICOM metadata via v4).
  - Builds batches of up to --batch-size DICOM images without splitting a study.
  - Deletion/cleanup after each batch:
      * output folders for non-flagged patients (<5% risk) are deleted;
      * raw input DICOMs are deleted only for studies that completed with a
        result (unless --keep-dicom is passed);
      * studies that errored or produced no usable view are retained for retry.
  - Per-batch Excel + flagged patient PDFs; final consolidated Excel, summary
    PDF and consolidated flagged-patient PDF.

All core logic (segregation, ROI crop, mammoscreen inference, Excel/PDF
rendering) is imported from batch-dicom-processor-v4.py so v4 remains the
reference implementation.

Run with uv (same venv):
    uv run batch-dicom-processor-v5.py [--input-dir input] [--batch-size 100]
"""

import os
import sys
import shutil
import argparse

# Reuse the v4 engine (same directory, same venv; filename has dashes -> importlib)
import importlib.util as _ilu

_spec = _ilu.spec_from_file_location(
    "batch_dicom_processor_v4",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "batch-dicom-processor-v4.py"),
)
_v4 = _ilu.module_from_spec(_spec)
sys.modules["batch_dicom_processor_v4"] = _v4
_spec.loader.exec_module(_v4)

BASE_DIR = _v4.BASE_DIR
DEFAULT_INPUT_DIR = _v4.DEFAULT_INPUT_DIR
DEFAULT_OUTPUT_DIR = _v4.DEFAULT_OUTPUT_DIR
load_mammo_model = _v4.load_mammo_model
crop_breast_roi = _v4.crop_breast_roi
get_dicom_view_metadata = _v4.get_dicom_view_metadata
discover_dicom_studies = _v4.discover_dicom_studies
log_id_check = _v4.log_id_check
export_to_excel = _v4.export_to_excel
generate_summary_pdf = _v4.generate_summary_pdf
generate_flagged_patient_reports = _v4.generate_flagged_patient_reports
import numpy as np
import cv2
import torch
from PIL import Image

FLAG_THRESHOLD = 5.0


def build_batches(studies, batch_size):
    """Group studies into batches of at most `batch_size` DICOM files.
    A study is never split across batches."""
    batches, current, current_count = [], [], 0
    for study in sorted(studies, key=lambda s: s['scanned_date']):
        n_files = len(study['dcm_files'])
        if current and current_count + n_files > batch_size:
            batches.append(current)
            current, current_count = [], 0
        current.append(study)
        current_count += n_files
    if current:
        batches.append(current)
    return batches


def _prob_text(prob):
    return f"{prob:.1f}%" if prob is not None else "N/A"


def run_inference_on_study(model, device, output_dir, study):
    """Run mammoscreen inference on one study bundle (mirrors v4 logic)."""
    folder_name = study['folder_name']
    patient_id = folder_name
    p_name, p_age = study['patient_name'], study['patient_age']
    p_date, p_time = study['scanned_date'], study['scanned_time']
    dcm_files = study['dcm_files']

    print(f"  -> Study: {folder_name} | Name='{p_name or 'N/A'}' | Age={p_age} | Date={p_date}")

    patient_output_dir = os.path.join(output_dir, folder_name)
    os.makedirs(patient_output_dir, exist_ok=True)

    left_breast = {'cc': None, 'mlo': None}
    right_breast = {'cc': None, 'mlo': None}
    internal_pids_seen = set()
    failed_files = []
    saved_png_views = {}

    for file_path in dcm_files:
        filename = os.path.basename(file_path)
        try:
            internal_pid, lat, view = get_dicom_view_metadata(file_path)
        except Exception as e:
            print(f"     [ERROR] {filename}: {e}")
            failed_files.append(filename)
            continue
        if internal_pid:
            internal_pids_seen.add(internal_pid)

        try:
            img_array = model.load_image_from_dicom(file_path)
            img_array = cv2.normalize(img_array, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            img_array = crop_breast_roi(img_array)
        except Exception as e:
            print(f"     [ERROR] {filename}: {e}")
            failed_files.append(filename)
            continue

        base_name = os.path.splitext(filename)[0]
        png_out_path = os.path.join(patient_output_dir, f"{base_name}_{lat}_{view}.png")
        Image.fromarray(img_array).save(png_out_path)

        if view != 'UNK' and lat != 'UNK' and '_Ann_' not in filename:
            saved_png_views[f"{lat}_{view}"] = png_out_path

        if view == 'UNK' or lat == 'UNK':
            continue

        view_key = 'mlo' if view == 'MLO' else 'cc'
        target = left_breast if lat == 'L' else right_breast
        target[view_key] = img_array

    log_id_check(folder_name, internal_pids_seen, os.path.join(output_dir, 'audit_log.txt'))

    # Single-view duplication fallback (same as v4)
    duplicated_sides = []
    for side, b_dict in [("Left", left_breast), ("Right", right_breast)]:
        if b_dict['cc'] is not None and b_dict['mlo'] is None:
            b_dict['mlo'] = b_dict['cc']
            duplicated_sides.append(side)
        elif b_dict['mlo'] is not None and b_dict['cc'] is None:
            b_dict['cc'] = b_dict['mlo']
            duplicated_sides.append(side)

    inference_payloads, side_labels = [], []
    if left_breast['cc'] is not None:
        inference_payloads.append(left_breast)
        side_labels.append("Left Breast (L)")
    if right_breast['cc'] is not None:
        inference_payloads.append(right_breast)
        side_labels.append("Right Breast (R)")

    if not inference_payloads:
        print(f"  [SKIP] No usable CC/MLO pair for {folder_name}.")
        return None

    with torch.inference_mode():
        output = model(inference_payloads, device=device)

    density_classes = ["A (Fatty)", "B (Scattered)", "C (Heterogeneous)", "D (Dense)"]
    left_prob = left_density = left_class = None
    right_prob = right_density = right_class = None
    side_results = []

    for p_idx, side_name in enumerate(side_labels):
        cancer_prob = output['cancer'][p_idx].item() * 100
        cancer_class = "Suspicious/Malignant" if cancer_prob > 50 else "Negative/Benign"
        density_class = density_classes[output['density'][p_idx].argmax(0).item()]
        side_results.append((side_name, cancer_prob, cancer_class, density_class))
        if "Left" in side_name:
            left_prob, left_density, left_class = cancer_prob, density_class, cancer_class
        else:
            right_prob, right_density, right_class = cancer_prob, density_class, cancer_class

    # Per-patient text report (same content as v4; deleted later if non-flagged)
    txt_filepath = os.path.join(patient_output_dir, f"Study_Report_{patient_id}.txt")
    with open(txt_filepath, 'w') as f:
        f.write("=== CLINICAL AI MAMMOGRAPHY STUDY REPORT ===\n")
        f.write(f"Patient ID   : {patient_id}\n")
        f.write(f"Folder       : {folder_name}\n")
        if p_name:
            f.write(f"Patient Name : {p_name}\n")
        if p_age != "N/A":
            f.write(f"Age          : {p_age}\n")
        if p_date != "Unknown Date":
            f.write(f"Scanned Date : {p_date}\n")
        if p_time != "Unknown Time":
            f.write(f"Scanned Time : {p_time}\n")
        if failed_files:
            f.write(f"WARNING      : {len(failed_files)} file(s) failed to process: {', '.join(failed_files)}\n")
        f.write("--------------------------------------------\n\n")
        for side_name, cancer_prob, cancer_class, density_class in side_results:
            f.write(f"--- {side_name.upper()} ---\n")
            f.write(f"Cancer Probability : {cancer_prob:.1f}% ({cancer_class})\n")
            f.write(f"Breast Density     : {density_class}\n")
            side_word = side_name.split()[0]
            if side_word in duplicated_sides:
                f.write("NOTE: Only a single view was available for this side. The second view\n")
                f.write("was duplicated to satisfy model input requirement (lower confidence).\n")
            f.write("--------------------------------------------\n\n")

    flagged = (left_prob is not None and left_prob >= FLAG_THRESHOLD) or \
              (right_prob is not None and right_prob >= FLAG_THRESHOLD)

    print(f"  [DONE] L={_prob_text(left_prob)} R={_prob_text(right_prob)} "
          f"| Flagged={'YES' if flagged else 'NO'}")

    return {
        "scanned_date": p_date,
        "scanned_time": p_time,
        "patient_id": patient_id,
        "patient_name": p_name,
        "patient_age": p_age,
        "left_prob": left_prob,
        "left_density": left_density,
        "left_finding": left_class,
        "right_prob": right_prob,
        "right_density": right_density,
        "right_finding": right_class,
        "single_view": ", ".join(duplicated_sides) if duplicated_sides else "None",
        "flagged": flagged,
        "notes": f"{len(failed_files)} file(s) failed" if failed_files else "OK",
        "image_paths": saved_png_views,
    }


def cleanup_batch(output_dir, records, batch_studies, processed_studies, keep_dicom=False):
    """Delete non-flagged patient output folders; delete source DICOMs ONLY for
    studies of this batch that completed with a result.

    Studies that errored or were skipped (no usable CC/MLO pair) are left
    untouched — both their output and raw DICOMs stay for inspection/retry.
    """
    flagged_ids = {r['patient_id'] for r in records if r.get('flagged')}
    completed_ids = {s['folder_name'] for s in processed_studies}
    removed, kept, retained = 0, 0, 0
    for study in batch_studies:
        folder = study['folder_name']
        if folder in flagged_ids:
            kept += 1
            continue
        if folder not in completed_ids:
            retained += 1
            continue
        pdir = os.path.join(output_dir, folder)
        if os.path.isdir(pdir):
            shutil.rmtree(pdir, ignore_errors=True)
        removed += 1

    if not keep_dicom:
        n_removed, n_failed = 0, 0
        for study in processed_studies:
            for path in study['dcm_files']:
                if not os.path.exists(path):
                    continue
                try:
                    os.remove(path)
                    n_removed += 1
                except OSError as e:
                    n_failed += 1
                    print(f"  [WARN] Could not delete {path}: {e}")
        print(f"  [CLEANUP] Deleted {n_removed} raw input DICOM file(s) from this batch."
              + (f" {n_failed} failed." if n_failed else ""))

    print(f"  [CLEANUP] Kept {kept} flagged folder(s); deleted {removed} non-flagged folder(s)."
          + (f" {retained} errored/skipped study output(s) retained." if retained else ""))


def process(input_dir, output_dir, batch_size, device_str, keep_dicom,
            start_date=None, end_date=None, skip_pdf=False):
    if batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    print("=" * 72)
    print("MAMMOGRAPHY CHUNKED PROCESSOR - KEEP FLAGGED ONLY (V5)")
    print("=" * 72)
    print(f"Input Directory : {input_dir}")
    print(f"Output Directory: {output_dir}")
    print(f"Batch Size      : {batch_size} images")
    if start_date or end_date:
        print(f"Date Filter     : {start_date or 'Beginning'} to {end_date or 'Present'}")

    os.makedirs(output_dir, exist_ok=True)
    device = torch.device(device_str) if device_str else \
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] {device}")

    studies = discover_dicom_studies(input_dir, start_date=start_date, end_date=end_date)
    if not studies:
        print(f"[INFO] No DICOM studies found in: {input_dir}")
        return

    batches = build_batches(studies, batch_size)
    total_files = sum(len(s['dcm_files']) for s in studies)
    print(f"[FOUND] {len(studies)} studies | {total_files} DICOM files | "
          f"{len(batches)} batch(es) of ~{batch_size}")

    model = load_mammo_model(device)

    all_records = []

    for b_idx, batch in enumerate(batches, 1):
        n_files = sum(len(s['dcm_files']) for s in batch)
        print(f"\n[BATCH {b_idx}/{len(batches)}] {len(batch)} studies | {n_files} images")
        print("-" * 60)

        batch_records = []
        processed_studies = []
        for study in batch:
            try:
                rec = run_inference_on_study(model, device, output_dir, study)
            except Exception as e:
                print(f"  [ERROR] Study {study['folder_name']} failed: {e}")
                print("          Raw DICOMs for this study will be retained for retry.")
                continue
            if rec is None:
                print("          No usable view for this study; raw DICOMs will be retained.")
                continue
            processed_studies.append(study)
            batch_records.append(rec)

        # Reports for this batch (flagged patients only)
        if batch_records:
            if not skip_pdf:
                generate_flagged_patient_reports(output_dir, batch_records, consolidated=False)
            export_to_excel(
                batch_records,
                os.path.join(output_dir, f"mammography_summary_batch{b_idx}.xlsx")
            )

        # Delete non-flagged outputs + this batch's processed raw DICOMs
        cleanup_batch(output_dir, batch_records, batch, processed_studies, keep_dicom=keep_dicom)
        all_records.extend(batch_records)

    # Final consolidated reports for the whole run
    if all_records:
        export_to_excel(all_records, os.path.join(output_dir, 'mammography_summary.xlsx'))
        generate_summary_pdf(output_dir)
        if not skip_pdf:
            # Rebuild individual + consolidated flagged PDFs from ALL batches
            generate_flagged_patient_reports(output_dir, all_records, consolidated=True)
        flagged = sum(1 for r in all_records if r['flagged'])
        print(f"\n[FINAL] {len(all_records)} studies processed | {flagged} flagged | "
              f"consolidated Excel + summary PDF written to: {output_dir}")
    else:
        print("\n[FINAL] No studies produced a record; no reports written.")

    print("=" * 72)
    print("ALL BATCHES COMPLETED.")
    print("=" * 72)


def main():
    parser = argparse.ArgumentParser(
        description="Mammography DICOM Chunked Processor - Keep Flagged Only (v5)"
    )
    parser.add_argument('--input-dir', default=DEFAULT_INPUT_DIR,
                        help=f"Flat/unorganized DICOM input folder (default: {DEFAULT_INPUT_DIR})")
    parser.add_argument('--output-dir', default=DEFAULT_OUTPUT_DIR,
                        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})")
    parser.add_argument('--batch-size', type=int, default=100,
                        help="Number of DICOM images per processing batch (default: 100)")
    parser.add_argument('--start-date', default=None,
                        help="Filter studies on or after this date (YYYY-MM-DD or YYYYMMDD)")
    parser.add_argument('--end-date', default=None,
                        help="Filter studies on or before this date (YYYY-MM-DD or YYYYMMDD)")
    parser.add_argument('--device', default=None, help="'cuda' or 'cpu'")
    parser.add_argument('--keep-dicom', action='store_true',
                        help="Do NOT delete raw input DICOMs after processing (default: delete)")
    parser.add_argument('--skip-pdf', action='store_true',
                        help="Skip generating flagged-patient PDF reports")
    args = parser.parse_args()

    process(args.input_dir, args.output_dir, args.batch_size, args.device, args.keep_dicom,
            start_date=args.start_date, end_date=args.end_date, skip_pdf=args.skip_pdf)


if __name__ == "__main__":
    main()
