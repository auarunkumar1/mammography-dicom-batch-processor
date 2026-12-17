# Changelog

All notable changes to the Mammography DICOM Batch Processor are documented here.
This project follows a simple `<major>.<minor>` versioning scheme per processor.

## [v5.0] - 2026-12-17

### Added
- `batch-dicom-processor-v5.py`: chunked, keep-flagged-only processor for
  **non-folder-specific (flat/unorganized) input folders**. It reuses v4's
  DICOM metadata auto-segregation engine to group files into studies.
- Chunked processing: studies are grouped into batches of up to `--batch-size`
  images (default: 100) and a study is never split across batches.
- Deletion / cleanup pass after every batch:
  - output folders of non-flagged patients (<5% malignancy risk) are deleted;
  - raw input DICOMs are deleted for each study that completed with a result;
  - `--keep-dicom` disables raw DICOM deletion;
  - studies that raised an error or produced no usable view are retained
    (output and raw DICOMs) for inspection/retry.
- Per-batch flagged-patient PDFs + per-batch Excel (`mammography_summary_batchN.xlsx`),
  plus final consolidated Excel (`mammography_summary.xlsx`), summary PDF, and
  consolidated flagged-patient PDF.
- CLI options: `--input-dir`, `--output-dir`, `--batch-size`, `--start-date`,
  `--end-date`, `--device`, `--keep-dicom`, `--skip-pdf`.

### Changed
- Deletion of non-flagged folders and raw DICOMs is restricted to studies that
  actually produced a result; errored/skipped studies are preserved.

## [v4.1] - 2026-12-17

### Added
- Print-ready A4 landscape summary PDF rendered directly with ReportLab (all
  rows, repeating header), with LibreOffice headless conversion as a fallback
  using a temporary directory instead of a hardcoded `/tmp` path.
- Excel summary print setup: A4 landscape, fit-to-width, repeating title row.
- `generate_flagged_patient_reports(..., consolidated=True/False)` so batch
  processors can emit individual PDFs per batch and merge only at the end.
- `log_id_check(..., log_path=None)` optional audit log path.

### Changed
- Clarified that `--organize-input` is **copy-only**; originals are left untouched.

## [v4.0] - 2026-11-26

### Added
- Bulk/flat folder ingestion for PACS/workstation exports (non-folder-specific
  processing); studies are auto-segregated by `StudyInstanceUID` (fallback:
  `PatientID` + `StudyDate`) and given clean folder slug names.
- Backward-compatible pre-organized patient-folder mode (v3 behavior).
- CLI flags: `--input-dir`, `--output-dir`, `--start-date`, `--end-date`,
  `--organize-input`, `--device`, `--skip-pdf`.
- Flagged-patient (>5% risk) high-resolution 4-view PDF reports (RCC, LCC, RMLO,
  LMLO), consolidated multi-patient PDF, and consolidated Excel summary.
- `reportlab` and `pypdf` added to `requirements.txt`.

## [v3.1] - 2026-09-08

### Added
- Consolidated Excel summary export (`mammography_summary.xlsx`) with patient
  demographics, breast density, malignancy probabilities, and date grouping
  (master sheet + per-date tabs).

## [v3.0] - 2026-08-17

### Added
- Initial local-first mammography DICOM processor for pre-organized per-patient
  study folders (`input/<patient-id>/*.dcm`).
- `mammoscreen` inference for bilateral malignancy probability and ACR breast
  density (A–D), with single-view duplication fallback.
- Per-patient text reports, per-view PNG previews, DICOM view/laterality
  detection with safe `UNK` handling, and privacy-safe audit logging.
