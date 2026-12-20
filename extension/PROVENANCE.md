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
| `ese_calibration_homework.py` | `ese_calibration_homework.py` | `89047e3` (2026-11-22 09:20, source HEAD at import) | identical to the committed blob, copied unmodified |
| `ese_calibration_homework.ipynb` | `ese_calibration_homework.ipynb` | `89047e3` (2026-11-22 09:20, source HEAD at import) | identical to the committed blob, copied unmodified |

Both were taken with `git show 89047e3:<file>`, not from the source working tree. The source working tree had
uncommitted changes to the notebook (and to the figures in `results/ese_calibration/`); those are not included.
An earlier import of this branch (`feacdd1`) used the older version `a9f9aa6`; it was replaced on 2026-12-20.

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

### `extension/formal/results/uppaal_results.txt` (from `10-vv_assignment`, VIMMD052)

Source path `results/uppaal_results.txt`, last changed in `74e4707` (2026-11-22); identical to source HEAD `969c2a6`.
Recorded output of the UPPAAL 5.0.0 runs on the author's machine (per the source README) for the models above.


### `extension/data/olist/` (Kaggle "Brazilian E-Commerce Public Dataset by Olist", added for `extension/clean_pipeline_olist/`)

Licence CC BY-NC-SA 4.0. Downloaded manually by the author (zip `olist_archive.zip`, file dates 1 Oct 2021) and unpacked here; the folder is git-ignored. Files as used (name, size in bytes, SHA-256):

| File | Size | SHA-256 |
|---|---|---|
| `olist_customers_dataset.csv` | 9,033,957 | `983a422239e1712ded753b3bf9ecf47dc73f144d306029dcfa99e70a226883d2` |
| `olist_geolocation_dataset.csv` | 61,273,883 | `b514f6fc991b9566aeba02aa5d67e2c3630f034b60a0e05aa0d082a3b66d88d6` |
| `olist_order_items_dataset.csv` | 15,438,671 | `0bc4d068c4fe38cbb01bd90e8746e3c613fe7b4baef75fab7b0e329701c3e279` |
| `olist_order_payments_dataset.csv` | 5,777,138 | `4f713964f2815dbbaa40b9488268c55aac3627bfce5aa96cf58d1f3616de3cc0` |
| `olist_order_reviews_dataset.csv` | 14,451,670 | `012b61c7593e34f51fa614efdf802b9c7056ce6aae5307ddb93236e7cfc797d7` |
| `olist_orders_dataset.csv` | 17,654,914 | `8df58ef3d2d7e9944010f7beecd9b75367f5588ec6e3c91cec19ae3345ef9ecf` |
| `olist_products_dataset.csv` | 2,379,446 | `3e6569628a17fbc75fd206ee357b59e20364b9afa90f5b6cd5b4d624c58aa9cc` |
| `olist_sellers_dataset.csv` | 174,703 | `1f643d2b950373b85735e7794b20986f528d7a000432e7c6f9bcbb44d0846a0e` |
| `product_category_name_translation.csv` | 2,613 | `a81f0d1f27b27e7293f761bc79e3ce8f348ee39c4b3ed3e49bde38f478586278` |

Used by the loader: orders, order items, products, customers, sellers, payments, reviews (only to list `review_score` as an excluded outcome column) and the category translation. The geolocation file is not used.

## BPI Challenge 2019 (task 9, feasibility only)

- Source: van Dongen, B.F. (2019), BPI Challenge 2019, 4TU.ResearchData, https://doi.org/10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1 (4TU article 12715853), licence CC BY 4.0.
- Downloaded file: `extension/data/bpic2019/BPI_Challenge_2019.xes` (git-ignored), from https://data.4tu.nl/file/35ed7122-966a-484e-a0e1-749b64e3366d/864493d1-3a58-47f6-ad6f-27f95f995828
- Size: 728,558,522 bytes. SHA-256: `af63bc687fc4152f2123b05c3af7772b37ef3fce2d3f67f812666c9e356baae7`. MD5: `4eb909242351193a61e1c15b9c3cc814` (matches the 4TU metadata).
- Derived (git-ignored): `events.csv.gz` (1,595,923 events) and `cases.csv.gz` (251,734 cases), written by `extension/bpic2019_feasibility/loader.py`.
