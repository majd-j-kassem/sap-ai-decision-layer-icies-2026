# Provenance of imported course artefacts

All files below were copied **as-is, without modification** from two course repositories (BME) into this
`journal-extension` branch. Where a copy was verified, it was compared byte-for-byte (`cmp`) with the committed
version in the source repository.

Paper baseline for this branch: tag `icies-2026-camera-ready` (commit `ed80579`).

## Source repositories

| Short name | Origin | Local path | HEAD at import (2026-12-20) |
|---|---|---|---|
| `empirical_data_modeling` | https://github.com/majd-j-kassem/empirical_data_modeling | `PhD_Research_Workspace/empirical_data_modeling` | `89047e36d293a52e431cca4a1f617d05411440fa` |
| `10-vv_assignment` | https://github.com/majd-j-kassem/vv-ai-decision-support-supply-chain | `PhD_Research_Workspace/10-vv_assignment` | `969c2a67eb71dc9cf0ece3800af4a226d250dd7f` |

## Courses

| Course | Where | Date |
|---|---|---|
| Empirical Systems Engineering and Modeling (ESE 2026), homework: decision-relevant risk calibration | BME | homework committed 2026-11-22 |
| Verification and validation course VIMMD052, homework option 1: V&V of the ICIES 2026 decision layer | BME | repository committed 2026-11-22 (files from 2026-11-15 to 2026-11-22) |

## Imported files

### `extension/calibration/` (from `empirical_data_modeling`, ESE 2026)

| File | Source path | Commit | Status |
|---|---|---|---|
| `ese_calibration_homework.py` | `ese_calibration_homework.py` | content identical to `a9f9aa6` (also `22a905b`) | copied unmodified |
| `ese_calibration_homework.ipynb` | `ese_calibration_homework.ipynb` | content identical to `a9f9aa6` (also `22a905b`) | copied unmodified |

**Caveat: these are not the latest version.** They match the source repository at `a9f9aa6`
(2026-11-22 09:03), not at its HEAD `89047e3`. The later commits `cd0da03` ("Review pass: prior-shift mechanism,
calibration test, lineup, hypothesis log") and `89047e3` (generative-AI statement) changed both files, and the
source working tree has further uncommitted changes to the notebook and to `results/ese_calibration/`.
The copies therefore lack the §1.4 data-quality section, the hypothesis log and the AI-use statement.
They were left unmodified on purpose; refresh from `empirical_data_modeling` before building on them.

### `extension/formal/` (from `10-vv_assignment`, VIMMD052)

Last commit touching all of the files below: `74e4707` (2026-11-22 00:27). Source HEAD is `969c2a6`.
Source working tree was clean at import.

| File | Source path | Status |
|---|---|---|
| `run_vv_validation.py` | `validation/run_vv_validation.py` | identical to source HEAD |
| `vv_summary.txt` | none in the source repo | **no source counterpart**: the output written by `run_vv_validation.py` (line 130), dated 2026-11-15. Not verifiable against a commit. |
| `FORMAL_REQUIREMENTS.md` | `formal/FORMAL_REQUIREMENTS.md` | identical to source HEAD; requirements table FR-01..FR-11 (EARS, temporal logic, evidence) |
| `requirements/requirements.py` | `requirements/requirements.py` | identical to source HEAD; the 39 requirements |
| `results/traceability_matrix.csv` | `results/traceability_matrix.csv` | identical to source HEAD; requirement to method to status traceability |

### `extension/formal/uppaal/` (from `10-vv_assignment/formal/uppaal/`, VIMMD052)

All identical to source HEAD. Timed SLA models for FR-03b (T = 2, 4, 8) and the queries:

- Queries: `sla.q`
- Models: `sla_spec_sla_T{2,4,8}.xml`, `sla_late_timeout_T{2,4,8}.xml`, `sla_no_timeout_T{2,4,8}.xml`
- Generator and runner: `gen_models.py`, `run.sh`

UPPAAL results (`results/uppaal_results.txt` in the source) were not imported. The source README states that
UPPAAL 5.0.0 was run on the author's machine.
