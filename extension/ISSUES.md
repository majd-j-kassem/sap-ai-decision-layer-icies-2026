# Verification of the five issues in `extension/formal/vv_summary.txt`

Baseline: `icies-2026-camera-ready` (`ed80579`). All five issues are **confirmed** by a fresh run in this repo
(`reproduction/verify_issues.py` → `reproduction/verify_issues_output.json`; environment and commands in
`REPRODUCTION.md`). Numbers marked (vv) are the earlier V&V figures; where mine differ, both are given.
**No fix has been applied.** Paper line numbers refer to `latex/release/ICIES2026_Kassem_Explainable__SAP.tex`.

Notation: "script-12 model" = LightGBM of `12_decision_layer.py` (balanced, 200 trees, min_child 50, trained on the 80% split).
"Served model" = `models/lightgbm_model.joblib` (script 09, 300 trees, no class weight, **fitted on all 180,519 rows**,
`09_xgboost_lightgbm.py:372`).

---

## Issue 1: Calibration is measured, not performed

- **Paper says:** "calibrated prediction probabilities were transformed into operational risk levels" (abstract, line 94);
  "The calibrated probability estimates were transformed into operational risk states" (line 886); BS = 0.1941, ECE = 0.0046 (line 848).
- **Evidence:**
  - `12_decision_layer.py` has no calibration step. Probabilities come straight from `predict_proba` (line 229) into `classify_risk` (line 125). No `Calibrated…`, `isotonic` or `sigmoid` appears in the file.
  - Script-12 model, raw probabilities on the test split: **ECE10 = 0.0367**, Brier 0.1970. Mean p = 0.5116 against an observed late rate of 0.5483.
  - Same model with isotonic calibration (`CalibratedClassifierCV`, cv=5, fitted on train only): **ECE10 = 0.0023**, Brier 0.1953, AUC 0.7303 (vv: 0.0367 → 0.0024).
  - The paper's ECE 0.0046 is not the script-12 model's. It is the served model (fitted on all rows) evaluated on the test rows; the Brier and ECE match to 6 digits and all nine reliability bins match the committed `table_calibration.csv` (see `REPRODUCTION.md`, mismatch 4).
  - Script 18 (the one that writes the calibration outputs) uses a third configuration (no class weight): raw ECE10 = 0.0067, Brier 0.1957. That is nearly calibrated without any calibration step, but it is not the model that makes the decisions in script 12.
  - Calibration changes the bands. With isotonic probabilities and the 0.50/0.75 cuts, MEDIUM shrinks from 6,308 rows (17.5%) to 324 (0.9%) and HIGH grows from 6,364 to 12,512.
- **Status:** **CONFIRMED.** The word "calibrated" is not supported for the decision-layer model, and the reported ECE belongs to a different model with test-row leakage (issue 3).
- **Proposed fix (journal version):**
  1. Use one model for all reported numbers.
  2. Split train / calibration / test (e.g. 60/20/20, seed 42). Fit the base model on train, fit isotonic or Platt on the calibration split, and report raw and calibrated ECE and Brier on the untouched test split. Report a reliability diagram with bin counts.
  3. Either drop `class_weight="balanced"` or calibrate after it.
  4. Re-derive the band thresholds on the calibrated probabilities, since the 0.50/0.75 cuts change meaning.
  5. Otherwise remove "calibrated" from the abstract and Section 5.

## Issue 2: Two risk policies (0.50/0.75 vs 0.30/0.70)

- **Paper says:** risk categories "defined using predefined probability thresholds" (line 768). No numeric values appear in the paper text, and the HITL share is 35.10% (line 939).
- **Evidence (where each is used):**

| Policy | Where | Used for |
|---|---|---|
| HIGH ≥ 0.75, MEDIUM ≥ 0.50 | `12_decision_layer.py:125-132`; `14_human_in_the_loop.py:24` | risk table, HITL 12,672 (35.10%), Table `risk_effectiveness` |
| HIGH ≥ 0.70, MEDIUM ≥ 0.30 | `27_end_to_end_economic_evaluation.py:24-28`; `26_end_to_end_evaluation.py:55-58`; `src/api/decision_api.py:37-39` | economics (3.40%), end-to-end evaluation, the SAP workflow/API simulation |

  - Disagreement between the two policies on the script-12 model, test split: **79.70%** of the 36,104 rows get a different band (vv: 79.70%). On the 300-tree model: 67.50%.
  - Review rate: 35.10% under 0.50/0.75, **98.91%** under 0.30/0.70 (script-12 model); 99.65% on all rows with the served model (`27…:100` escalates every non-LOW order).
  - Under 0.30/0.70 the bands are LOW 395 / MEDIUM 23,606 / HIGH 12,103. The MEDIUM late rate is 39.5% and the LOW late rate is 33.7%, so the MEDIUM band is nearly as late as LOW.
- **Status:** **CONFIRMED.** The HITL result and the economic result come from different policies, and the paper text does not state either.
- **Proposed fix:**
  1. Define one policy (thresholds in a single config or module, e.g. `src/decision/`) and import it from scripts 12, 14, 26, 27 and the API.
  2. State the thresholds in the paper, and add a test that fails if two components disagree.
  3. Re-run HITL and economics under the same policy.
  4. Add a threshold-sensitivity table (HITL load, late rate per band and saving per policy) so the choice is justified rather than assumed.

## Issue 3: The 3.40% saving: which policy, rows and model

- **Paper says:** baseline $9,897,690.45, policy $9,561,435.12, saving $336,255.34 = 3.40%; 30/49 beneficial scenarios (lines ~958-985).
- **Evidence:**
  - Reproduced exactly from `27_end_to_end_economic_evaluation.py`: **policy 0.30/0.70 (line 24-28), all 180,519 rows, served model** (`MODEL_PATH` line 7, fitted on all rows). The cost is the expected cost from predicted probabilities (`baseline = p × 100`), not outcomes. `C_L = 100`, `C_I = 10`, HIGH residual factor 0.60 (line 42) and no reduction for MEDIUM are assumptions.
  - Is the served model trained on the test rows? **Yes.** `09_xgboost_lightgbm.py:372` fits on `(X, y)`, all rows. AUC on the 36,104 test rows: served **0.7447** vs a train-only refit with the same parameters **0.7305** (gap +0.0142). (vv: 0.7447 vs 0.7311 using the script-12 parameters, gap +0.0136.) Mean absolute probability difference on the test rows: 0.0077.
  - By band (all rows, 0.30/0.70): HIGH saves $1,506,435; MEDIUM **loses $1,170,180** (117,018 orders × $10, no benefit assumed); LOW 0. The net 3.40% is the sum of a gain from one band and a loss from another.
  - Same cost model under the paper's 0.50/0.75 policy: served model, all rows **13.16%**; served, test rows 13.11%; train-only refit, test rows 12.97%; script-12 model, test rows **5.87%** (vv: 5.87%). With 0.30/0.70 on the script-12 model: 2.43% (vv: 2.43%).
  - On test rows only, the served model with 0.30/0.70 gives 3.45%, so the headline 3.40% is robust to the leakage but not to the policy.
- **Status:** **CONFIRMED.** The saving comes from the 0.30/0.70 policy, all rows and the all-rows model; the paper's other results use 0.50/0.75, a train-only model and test rows. The saving is an expected-cost calculation, not a measured one.
- **Proposed fix:**
  1. Compute the economics with the same train-only model and the same policy as the rest of the paper, on the test split only.
  2. Use observed outcomes (`y`) for the realised cost alongside the expected cost.
  3. State the 0.60 effectiveness and the MEDIUM assumption in the text, with a sensitivity analysis. Report the per-band split of the saving, or justify intervening on MEDIUM.
  4. Report the result under both policies.
  5. If a deployment model is needed, say so explicitly and keep it out of the evaluation.

## Issue 4: MEDIUM late rate differs from the paper

- **Paper says:** P(late | MEDIUM) = 0.6789, P(late | HIGH) = 0.9320, HIGH–LOW = 54.65 pp (lines 778-779; table, line ~812).
- **Evidence:**
  - Re-running `12_decision_layer.py` with the paper policy (script-12 model, test split): LOW 0.3855 (n = 23,432), **MEDIUM 0.7670** (n = 6,308), **HIGH 0.9310** (n = 6,364). Gap 0.5455.
  - Root cause: `17_decision_effectiveness.py:31` aggregates `observed_late_rate` with an unweighted `"mean"` over the rows of `decision_layer_summary.csv`, which has one row per (risk level, action). MEDIUM is 39 orders at 0.5897 (`MONITOR_ORDER`) and 6,269 at 0.7681 (`REVIEW_SHIPPING_PLAN`); their unweighted mean is 0.6789. HIGH is 1,310 at 0.9336 and 5,054 at 0.9304, so the unweighted mean is 0.9320. `mean_risk` (line 30) has the same flaw. The same script then builds the χ² contingency table from the rounded, mis-weighted counts.
  - The stronger MEDIUM rate (vv: 0.7670, 95% CI [0.7581, 0.7777]) means the paper understated MEDIUM, and the claim "monotonic increase" holds.
- **Status:** **CONFIRMED** (and the cause is a code bug, not randomness).
- **Proposed fix:**
  1. Aggregate from the row-level `decision_layer_results.csv`, or weight by `orders`.
  2. Recompute χ², the HIGH–LOW gap, Table `risk_effectiveness`, `table_decision_effectiveness.*`, `risk_effectiveness.pdf` and the paper claims files.
  3. Report counts and 95% intervals per band.
  4. Update the paper text (lines 778-779, the table, and the "54.65 percentage points" sentence).

## Issue 5: Feature-tuple duplication, conflicting labels and train/test overlap

- **Paper says:** nothing on duplicates; it presents the 0.73 ROC-AUC as the performance of "five supervised models".
- **Evidence** (the 5 model features: Shipping Mode, Market, Order Region, Order Item Quantity, Product Price; 180,519 rows):
  - **8,045** distinct feature tuples.
  - **4,036** tuples carry both labels; they cover **169,716 rows = 94.02%** of the data (vv: 169,716, 94.0%).
  - **98.41%** of the test rows have a feature tuple that also occurs in the training split (4,580 distinct test tuples) (vv: 98.4%).
  - Ceiling: an oracle that assigns each tuple its own late rate (in-sample, optimistic) reaches ROC-AUC 0.7657 and accuracy 0.7065. The models reach 0.7305 AUC and 0.6965 accuracy, which is close to the data's ceiling.
  - Consequence: a random split is almost a within-tuple split, so the holdout does not test generalisation to unseen configurations, and the features cannot separate most orders.
- **Status:** **CONFIRMED.**
- **Proposed fix:**
  1. Report the tuple statistics and the ceiling in the paper, with the AUC read against it.
  2. Add a grouped evaluation (group by tuple or by `Order Id`/customer) next to the random split.
  3. Aggregate to tuple level for calibration plots, or add informative features, and say which.
  4. Soften the claims about discrimination accordingly.

---

## Cross-cutting observations (not part of the five issues)

- The paper's headline model is "the selected LightGBM", yet its abstract says Random Forest has the best CV ROC-AUC (0.7311). Three different LightGBM configurations feed the three result groups: script 12 (risk bands, HITL), script 18 (calibration code) and script 09 (served model, calibration numbers and economics).
- Committed artefacts disagree with each other: `calibration_summary.csv` (ECE 0.0067) vs the paper and `table_calibration.csv` (ECE 0.0046), and a stale `paper_table_advanced_models.csv` (see `REPRODUCTION.md`).
- `24_sap_workflow_simulation.py` requires a running API, so the full pipeline is not reproducible in one command without starting it.
