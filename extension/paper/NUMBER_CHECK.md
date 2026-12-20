# Number check, third pass (Task 6: 02_related_work, 04_method, 06_discussion, 08_declarations, appendix_corrections)

Your text was not edited. Checked against `clean_pipeline/results`, `config.yaml`, `git` and the table sources.

| file:line | your text | check | result |
|---|---|---|---|
| 02_related_work | no numbers (citations only); all 31 bib keys resolve (no undefined citation in the build) | `main.log`, `main.blg` | ok |
| 04_method.tex:38 | "1{,}000 resamples", "285 test days" | `config.yaml` bootstrap n = 1000; 285 test days in `run_manifest_task3.json` | ok |
| 04_method.tex:52 | "65 automated tests (56 for the pipeline, 9 for the paper build)" | `pytest --collect-only`: 56 pipeline + 10 paper = **66** (new test for units and the new tables); the Olist folder adds 8 more | **mismatch: 65 -> 66** (74 with the Olist tests) |
| 06_discussion.tex:16 | "sending MEDIUM orders to review only ... loses 1.1k [0.6, 1.8] at load 2.0" (equal-effect variant) | `partT3_results.csv.gz`, strategy vor, `equal_effect`, load 2.0: d_medium_review_only = -1110.3 [-1801.6, -582.1] | ok |
| 06_discussion.tex:16 | "the size of the calibration effect depends on the cost model, while its direction does not" | `T_sens.csv` (new): the gain of prior-shift over raw (no review, load 1.0) is 32--134k when a MEDIUM intervention has no effect (factor 1.0) but only -0.8 to +1.7k when MEDIUM interventions work as well as HIGH ones (factor 0.6); it is slightly negative in 3 of 9 cost cells (late/intervention cost 50/10: -0.2k, 50/20: -0.8k, 100/20: -0.3k) | **the size claim holds, the direction claim does not hold without qualification**: with effective MEDIUM interventions the gain is about zero and its sign varies |
| 08_declarations | repository URL | equals `git remote get-url origin` without `.git`; branch `journal-extension` and tag `icies-2026-camera-ready` exist | ok |
| appendix_corrections | "all 34 scripts", "published seed" | `extension/REPRODUCTION.md` (34 scripts) | ok |

## Part B results (new)

**T1b.** All eight models and baselines at the order and temporal split, sets A and B, are in `tables/T1b.tex` from `model_metrics.csv` (all cells existed; nothing was recomputed).

**T_sens (cost sensitivity).** Class-weighted LightGBM, set A, temporal split, reference reviewer, thresholds 0.50/0.75, prior-shift; capacity C as in the main analysis. 18 cost combinations x loads 1.0 and 2.0 = 36 cells. The main cell (100, 10, 1.0) reproduces the task 3 grid.
- *Value of review rule beats all four alternatives (no review, FIFO, top-C confident, top-C uncertain; paired 95% CI above zero):* 27 of 36 cells (12 of 18 at load 1.0, 15 of 18 at load 2.0). The 9 cells where it does not are all high-intervention-cost cells (late/intervention 50/10, 50/20, 100/20 at load 1.0, both MEDIUM factors; 50/20 at load 2.0; 200/5 with factor 0.6 at load 2.0), where it ties the best alternative. It beats no review in 35 of 36 cells.
- *FIFO worse than no review:* 18 of 36 cells (6 of 18 at load 1.0, 12 of 18 at load 2.0), and FIFO is significantly BETTER than no review in 12 of 36 cells, all with high intervention cost (a larger intervention cost makes the band actions unprofitable, so any review helps). The statement "FIFO is worse than no review in most loaded settings" therefore holds for the reference costs but not across the cost grid.
- *Calibration (prior-shift vs raw, no review):* +32 to +134k when MEDIUM interventions have no effect (the paper's cost model); -0.8 to +1.7k when they work (factor 0.6).

---

# Number check, second pass (after your corrections to 03_case, 04_method, 05_results)

Result: **no remaining mismatches.** Mismatches 1-8 of the first pass are resolved; 9 (Alashwal AUC 0.7414, publisher abstract) is accepted. New numbers in the corrected text were re-checked: 99.6% (clean pipeline, 0.9961), 13.2% and 12.7% (`cost_icies_reproduction.csv`), 65 tests = 56 + 9 (`pytest --collect-only`), Platt gaps 0.2/0.5 and isotonic/Venn-Abers 3.4 (`T2a`), 7.7--16.4 pp in 8 class-weighted cells and 0--4.4 for the plain model (`partA_calibration_methods.csv`), 1.6--3.7% (`partT3_results.csv.gz`), 0 of 600 FIFO and 75 of 1,200 top-C differences (`RESULTS_TASK2.md`). Sections 00, 01, 02, 06, 07 are unchanged since the first pass.

---

# First pass (kept for the record)


Checked against `tables/*.tex` and the result files in `extension/clean_pipeline/results/` and `verification/`. Your text was not edited.
Line numbers refer to the files in `sections/`. Everything not listed below matches its source.

## Mismatches

| # | file:line | your number | correct number | source | note |
|---|---|---|---|---|---|
| 1 | 04_method.tex:52 | "62 automated tests" | 65 (56 pipeline + 9 paper) | `pytest --collect-only` | 62 was the total at the previous run, before the paper tests were extended |
| 2 | 05_results.tex:15 | "8--16 pp ... confidence intervals above zero in all 16 cells" | class-weighted model: 8 cells, 7.7--16.4 pp, CI above zero in 8/8. Plain model: 0.0--4.4 pp, and Platt on the temporal split is 0.0 with a lower CI bound of 0.0, so not all 16 cells are above zero | `results/task2/partA_calibration_methods.csv` (`share_medium_to_high`, `_lo`) | "16 cells" counts both models; "8--16" holds for the class-weighted model only |
| 3 | 05_results.tex:27 | "1.6--5.5% of the total saving" (gain of the rule over no review) | feature set A, reference reviewer, loads 0.5--2.0: 1.6--3.7% (class-weighted 3.6, 2.9, 1.8, 1.6; plain 3.7, 3.0, 2.1, 1.7) of the rule's saving. 5.5% appears only for set B (set B: 5.2--6.2%) | `results/task3/partT3_results.csv.gz` (`d_none` / `saving`) | the text says set A unless stated otherwise |
| 4 | 03_case.tex:18 | "under 0.50/0.75 the same model and cost model give a saving of 12.7%" | same (served) model, all rows: 13.16%. 12.7% is the clean train-only model on test rows | `results/cost_icies_reproduction.csv`, rows "same model, paper policy" (0.1316) and "clean pipeline, paper policy" (0.127) | T6 mixes both; the sentence says "same model" |
| 5 | 03_case.tex:18 | "escalates 99.6% of orders" | 99.65% (served model, all rows), i.e. 99.7% when rounded to one decimal; clean pipeline: 99.6% | `results/cost_icies_reproduction.csv` (`escalation_share` 0.9965 and 0.9961) | rounding only |
| 6 | 05_results.tex:11 | "Platt, isotonic and Venn-Abers ... leave larger gaps at the thresholds" | Platt gap at 0.50 is 0.2 points (same as prior-shift 0.2) and 0.5 at 0.75 (prior-shift 0.4). Isotonic 3.4/0.7 and Venn-Abers 3.4/0.8 are clearly larger | `tables/T2a.tex`, `partA_calibration_methods.csv` | true for isotonic and Venn-Abers; not for Platt at 0.50 |
| 7 | 05_results.tex:32 | "in all settings, the threshold pair that is best under a perfect reviewer remains best" | holds for FIFO review (0 of 600 cells differ). With top-C review the best candidate differs in 75 of 1200 cells (none significant) | `RESULTS_TASK2.md`, summary of part B ranking; `results/task2/partB_ranking.csv` | needs the qualifier "with FIFO review" |
| 8 | 05_results.tex:15 | "Venn-Abers ... yields the lowest value here (113.0k)" | 113.0k is the lowest of the four correction methods; the raw model is lower (64.9k) | `tables/T2b.tex` | wording only |
| 9 | 05_results.tex:6 | "about 0.74 [Alashwal et al.]" | not checkable from this repo (the .bib holds no result values) | -- | external number, check against the paper |

## Checked and matching (selection)

- AUC: set A 0.726--0.735, set B item 0.800 [0.794, 0.805], order 0.769, temporal 0.766; set A 0.7311 as in ICIES (`T1`, `model_metrics.csv`, `T6`).
- 81% of item-split test orders also in train: 80.9% (`split_summary.csv`).
- Plain model ECE 0.0083, class-weighted 0.0363, prior-shift 0.0069, local gaps 8.1, 0.2, 0.4; prior-shift on plain 0.0441 (`T2a`). On the order split all four methods raise the ECE of the plain model (0.0055 to 0.018--0.041).
- Review share 35.1% raw, 35.5% prior-shift; MEDIUM 14.7 to 4.5%; HIGH 20.4 to 31.1%; value 64.9k [59.9, 70.2] to 131.1k [124.8, 138.0]; plain 130.6k (`T2b`). Review share changes by at most 1.1 points for the class-weighted model (bound "1.2" holds).
- Review strategies (`T3`): 133.6k at load 0.5, no review 131.1k, FIFO 126.9k and top-C confident 124.1k at load 1.5, losses of 6.3k and 9.9k at load 2.0, rule 136.1k and 133.3k, reviews per day 12.3 to 2.6 (rule) and 21.8 to 10.9 (FIFO), gain 2.2k [1.8, 2.6] at load 2.0.
- 224 main-scenario settings: rule beats FIFO and both top-C rules in 224/224; FIFO significantly worse than no review in 160, top-C confident in 173, top-C uncertain in 93.
- Planning gap positive in 224/224 (CI above zero); optimism positive in 224/224. Planning gap k=0: 2.4k at load 0.5; k=0.1: 2.5k to 4.6k; k=0.2: 2.4k to 9.3k; optimism 3.2k to 14.1k (reference reviewer, `T4`). Over the whole reviewer grid the optimism ranges from 1.7k to 18.3k.
- Verification (`T5a`, `T5b`): queue 50 and 69; rule 11--28; P4 30.9--75.9% (rounded 31--76), rule 1.3--17.5%, 0.0 in the secondary scenario; P5 up to 58% (fixed and rule) and 100% (ICIES) at loads of 1.5 and above; 48/48 configurations inside the Python CI; fixed-policy reviews per day within 0.1%; rule 10/16 within tolerance, 1.6--4.9% fewer in the main scenario.
- Case: 180,519 items, 98,977 late = 54.83%, 2015--2018, set A features (quantity, price, shipping mode, market, order region), 285 test days, 70/10/20, 1,000 bootstrap resamples, 200 SMC runs, eight classes, review share 35.10%, saving 3.40%, MEDIUM 0.679/0.767, 3.42% train-only, 34 scripts.
