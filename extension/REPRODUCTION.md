# Reproduction of the published ICIES 2026 numbers (parts A and B)

Baseline: tag `icies-2026-camera-ready` (`ed80579`). No original code or result file was changed. The pipeline
was run unchanged in an isolated copy (`scripts_and_models/` and `src/` copied, `results/` and `models/` empty),
so every output was written to the copy, never to the repo's `results/` or `models/`.

## Commands and environment

```
bash extension/reproduction/run_reproduction.sh <repo> <workdir>      # all scripts 01-34, then 24 with the API, then 29-34
python3 -I extension/reproduction/compare_results.py results <workdir>/results      # file-by-file diff (tolerance 1e-6 rel)
python3 -I extension/reproduction/verify_issues.py <repo> <workdir> extension/reproduction/verify_issues_output.json
```

`run_reproduction.sh` records the commands as I ran them. I ran them by hand in the same order and did not
re-execute the finished script as one unit. Raw outputs: `reproduction/compare_results_output.txt`,
`verify_issues_output.json`, `rerun_status.tsv`, and the small result files in `reproduction/rerun_results/`.

| Item | Value |
|---|---|
| Python | 3.12.3 |
| lightgbm / scikit-learn | 4.7.0 / 1.9.0 |
| pandas / numpy / scipy | 3.0.5 / 2.4.6 / 1.18.0 |
| xgboost / joblib / shap | 3.4.0 / 1.5.3 / 0.52.0 |
| OS / CPU | Linux 7.0.0-44-generic, Intel i7-6820HQ, 8 threads |
| Library pins | the installed versions equal every pin in `requirements.txt` that I checked (the ones above) |
| Dataset | `data/DataCoSupplyChainDataset.csv`, sha256 `fa6d022ed437155e1a2f0378710602848703c8a7f203f7ff5d77805bf8480aa6`, 180,519 rows. Not tracked by git (`.gitignore`), so its identity cannot be checked against the camera-ready commit. |
| Seed / split | `random_state=42`, stratified 80/20 (n_train 144,415, n_test 36,104). Scripts 09, 12 and 18 select identical test rows (checked). |
| Run date | 2026-12-20 |

### Script status
All 34 scripts ran. Two returned exit 1 on the first pass:
- `24_sap_workflow_simulation.py` POSTs to `http://127.0.0.1:8000/predict` and fails with "No workflow records were generated" when the API is not running. Script 34 needs its output.
- Both succeeded after I started `uvicorn src.api.decision_api:app` from the copy, re-ran 24, then re-ran 29-34 in order, and stopped the server.

## A. Comparison with the committed results

Of the 77 `results/*.csv|tex|json|md` files, 63 are identical to the committed ones (tolerance 1e-6). That
includes every file behind the following paper numbers.

**Reproduced exactly:**
- 180,519 rows; late rate 54.83% (98,977 / 81,542), `target_distribution_table.tex`
- χ² table (`chi_square_results_table.tex`)
- the model-performance table: CV ROC-AUC Random Forest 0.7311 ± 0.0026, CART 0.7300, LR 0.7299, XGBoost 0.7303, LightGBM 0.7300
- risk-band counts LOW/MEDIUM/HIGH = 23,432 / 6,308 / 6,364 and the LOW rate 38.55%
- HITL 12,672 of 36,104 = 35.10%. Simulated statuses: AUTOMATED 23,432, HUMAN_APPROVED 11,175, OVERRIDDEN 1,497; the 15% and 8% override rates are hard-coded at `14_human_in_the_loop.py:32-36`
- economics: baseline $9,897,690.45, decision cost $9,561,435.12, saving $336,255.34 = 3.40% (`end_to_end_economic_evaluation.csv`); 30 of 49 scenarios beneficial

### Mismatches (old = committed / paper, new = re-run)

| # | Quantity | Old | New | Likely cause |
|---|---|---|---|---|
| 1 | MEDIUM observed late rate (paper §Risk Stratification, Table `risk_effectiveness`, eq.) | 0.6789 | **0.7670** (6,308 rows; weighted) | **code path**: `17_decision_effectiveness.py:31` takes the unweighted mean of the per-action sub-group rates (MEDIUM = 39 rows at 0.5897 and 6,269 rows at 0.7681). The re-run of script 17 reproduces 0.6789 exactly, so it is not seed or version noise. |
| 2 | HIGH observed late rate | 0.9320 | 0.9310 | same cause: unweighted mean of 0.9336 (1,310 rows) and 0.9304 (5,054 rows) |
| 3 | HIGH–LOW gap (54.65 pp) | 0.5465 | 0.5455 | derived from 1-2 |
| 4 | Calibration: Brier / ECE (paper §Probability Calibration, `table_calibration.tex`) | 0.1941 / 0.0046 | 0.1957 / 0.0067 (committed script 18) | **code path**: the paper's values are what the *served* model (`models/lightgbm_model.joblib`, fitted on all 180,519 rows) gives on the test rows (Brier 0.194068, ECE 0.004642, and all nine bins match). Script 18 as committed trains on the 80% split only, so it cannot reproduce them. The committed `calibration_analysis.csv` and `calibration_summary.csv` already hold the new values, so the committed results are inconsistent with the paper's table. |
| 5 | `paper_claims_validation_v2.csv` calibration evidence | Brier 0.194068; ECE 0.004642 | 0.195652; 0.006749 | same cause as 4; also changes the derived `paper_claims_validation_v2.json`, `paper_final_results.json/.md` and `paper_results_summary.json` |
| 6 | `paper_table_advanced_models.csv` CV mean/std (LightGBM 0.7300 ± 0.0028) | ±0.0028 / ±0.0026 | ±0.0044 / ±0.0041 (max cell diff 0.0016) | **stale artefact**: the file was last committed on 2026-08-11 (`9d91c17`); `table_model_performance.csv`, which feeds the paper, agrees with the re-run. Holdout columns agree exactly. |
| 7 | `table_model_performance.tex` | has `\resizebox{...}{...}` wrapper | no wrapper | formatting only; the numbers are the same |
| 8 | `sap_audit_trail.csv`, `sap_workflow_audit_trail.csv`, `sample_sap_request.json` | timestamps and UUIDs | timestamps and UUIDs | non-deterministic by design (clock, `uuid4`) |

Files only in the committed `results/`: `decision_layer_pipeline.tex`, `model_comparison_chart.tex`. Both are hand-written LaTeX, not produced by any script. 20 EDA CSVs (`*_distribution.csv`, `chi_square_results.csv`, …) are produced by scripts 01-02 but were not committed.

No mismatch was found in the library-version, seed or data categories: the holdout metrics, CV scores, split, band counts and the economic result are all identical to the committed ones.

## B. Two questions

### B3. Share of `Late_delivery_risk = 1` in the full dataset
**98,977 / 180,519 = 54.829%** (late), 81,542 = 45.171% on time. Train 54.829%, test 54.830%.
Source: `verify_issues_output.json` (`late_rate_full`), matching `results/target_distribution.csv`.

### B4. Exact escalation / human-review rule
- Bands: `scripts_and_models/12_decision_layer.py:125-132` (`classify_risk`): **HIGH if p ≥ 0.75; MEDIUM if 0.50 ≤ p < 0.75; LOW otherwise.** `p` is the raw `pipeline.predict_proba(X_test)[:, 1]` (line 229); no calibration step.
- Escalated: `scripts_and_models/14_human_in_the_loop.py:24`: `human_review_required = risk_level ∈ {MEDIUM, HIGH}`, which is p ≥ 0.50. LOW is `AUTOMATED`. So the HITL rate is the share of rows with p ≥ 0.50, which is also the model's positive-class cut (`12_decision_layer.py:234`).
- Result: 12,672 of 36,104 = **35.10%**. The paper text gives no numeric thresholds, only "predefined probability thresholds".
- Other code uses different thresholds (details in `ISSUES.md`, issue 2): scripts 26/27 and `src/api/decision_api.py:37-39` use 0.30/0.70. Under them, `27_end_to_end_economic_evaluation.py:100` (`human_review = risk_level != "LOW"`) escalates 99.65% of orders (all rows, served model).

### B4b. Mean predicted probability vs observed late rate (test split, n = 36,104)

| Model (script, params) | mean p | observed late rate | Brier | ECE10 | AUC |
|---|---|---|---|---|---|
| script 12 (`class_weight="balanced"`, 200 trees, min_child 50) | **0.5116** | 0.5483 | 0.1970 | 0.0367 | 0.7311 |
| script 18 (no class weight, 300 trees) | 0.5491 | 0.5483 | 0.1957 | 0.0067 | 0.7305 |
| served model (script 09, fitted on all rows, 300 trees) | 0.5489 | 0.5483 | 0.1941 | 0.0046 | 0.7447 |

Under `class_weight="balanced"` the mean predicted probability is 3.2 pp below the observed rate. The three models used for the three groups of paper numbers are therefore three different LightGBM configurations.
