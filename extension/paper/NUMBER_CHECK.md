# Number check, seventh pass (Task 12: audit fixes, steps 1 to 11)

Your section files were not edited. This pass lists every new number produced in task 12, with its source, and the sentences in your sections that these numbers would change (marked **affects**). All numbers come from files in `paper/results_extra/` or from the generated tables; the scripts are `paper/task12_step*.py`.

## New numbers

| Step | Number | Source |
|---|---|---|
| 2 | DataCo item split (rows / orders / days): train 126,363 / 58,199 / 1,127; calibration 18,052 / 15,882 / 1,127; test 36,104 / 28,268 / 1,127 | `results_extra/split_sizes.csv`, `tables/S_splits.tex` |
| 2 | DataCo order split: train 126,095 / 46,026 / 1,127; calibration 18,035 / 6,575 / 1,126; test 36,389 / 13,151 / 1,127 | same |
| 2 | DataCo temporal split: train 126,360 / 42,160 / 739; calibration 18,052 / 6,004 / 105; test 36,107 / 17,588 / 285. Order shares are 64 / 9 / 27%, row shares 70 / 10 / 20% | same |
| 2 | Olist temporal: 67,529 / 9,647 / 19,294 orders; 476 / 42 / 96 days; late rate 7.8 / 5.9 / 3.5%. Olist random split: 611 / 604 / 608 days | same |
| 3 | UPPAAL sample: 200 runs x 285 days = 57,000 days per DataCo query; 200 x 96 = 19,200 per Olist query. Clopper-Pearson 95% intervals in T5a and T5o | `tables/T5a.tex`, `tables/olist/T5o.tex` |
| 4 | FIFO significantly worse than no review in 132 of 168 loaded settings (better in 24). By load 1.0 / 1.5 / 2.0: 32 / 48 / 52 of 56. By k = 0 / 0.05 / 0.10 / 0.20: 12 of 24, 36 of 48, 40 of 48, 44 of 48. By acc_0 = 0.90: 84 of 84; acc_0 = 0.95: 48 of 84 | `results_extra/fifo_harm_split.csv` |
| 4 | Break-even accuracy for reviewing a HIGH order: acc > 3p/(1+2p), i.e. 0.900 at p = 0.75 and 0.964 at p = 0.90 | `results_extra/fifo_breakeven.csv` |
| 5 | MEDIUM residual factor 0.6, class-weighted, set A, reference reviewer, loads 0.5 / 1.0 / 1.5 / 2.0. DataCo: no review 146.5k; FIFO 148.2 / 146.1 / 141.4 / 139.2k; rule 150.7 / 149.5 / 147.5 / 147.1k. Olist: no review -29.6k; FIFO 2.0 / -8.3 / -14.2 / -18.1k; rule 2.0 / -8.3 / -14.2 / -18.2k | `results_extra/medium06_values.csv`, `tables/T_medium06.tex` |
| 5 | Head-to-head at factor 0.6 (wins / n.s. / losses of 224). DataCo rule vs no review 168 / 56 / 0; vs FIFO, top-C confident, top-C uncertain 224 / 0 / 0. Olist rule vs no review 224 / 0 / 0; vs FIFO 14 / 210 / 0; vs top-C confident 0 / 224 / 0; vs top-C uncertain 14 / 210 / 0 | `results_extra/medium06_h2h.csv` |
| 6 | Accuracy that depends on the reviews done (reference reviewer, loads 0.5 / 1.0 / 1.5 / 2.0). DataCo: no review 131.1k; FIFO 133.6 / 133.4 / 132.7 / 132.5k; rule 136.1 / 136.1 / 135.7 / 135.3k; rule minus FIFO +2.5 / +2.7 / +3.0 / +2.8k (CIs exclude zero). Olist: no review -35.3k; FIFO -3.3 / -12.6 / -18.0 / -21.7k; rule -3.3 / -12.6 / -17.9 / -21.7k (difference to FIFO within noise) | `results_extra/accuracy_by_reviews.csv`, `tables/T_planned_acc.tex` |
| 7 | DataCo class-weighted, item level, signed gap (mean p minus observed rate). Raw: [0.45, 0.50) +0.082 (n = 173); [0.50, 0.55) +0.079 (n = 66); [0.70, 0.75) -0.036 (n = 4,430); [0.75, 0.80) +0.008 (n = 1,689). Prior-shift: -0.028 (n = 885); +0.135 (n = 169); -0.020 (n = 1,374); +0.011 (n = 5,004). Absolute gap in the +-0.05 windows: raw 0.081 at 0.50 and 0.023 at 0.75; prior-shift 0.002 and 0.004 | `results_extra/threshold_gaps.csv` |
| 8 | Olist random forest, 224 settings (wins / n.s. / losses): rule vs no review 168 / 56 / 0; vs FIFO 0 / 210 / 14; vs top-C confident 0 / 224 / 0; vs top-C uncertain 0 / 196 / 28. Share of escalated orders reviewed at load 0.5 / 1.0 / 1.5 / 2.0: 90 / 66 / 51 / 37% | `clean_pipeline_olist/results/cross/rf_h2h_counts.csv`, `rf_rule_review_share.csv` |
| 9 | BPIC users: main model 109; excluding the five busiest users 106 (only three of them are in the sample: the busiest user has no reversible entry, the second busiest has no reversal); excluding the five users with most errors 104. Criteria first written in `bpic2019_feasibility/PROMPT.md`, commit `22cd990` (2026-12-20 19:02:54 +0100), before the first analysis commit `8460ef7` (19:10:37) | `bpic2019_feasibility/results/q2_*.csv`, `git log` |
| 10 | Table A1 (T6) now also shows 13.2% (0.50/0.75, all rows, served model) and 99.65% escalated (0.30/0.70, same model); clean pipeline 12.7% / 3.42% / 99.6% | `tables/T6.tex`, `clean_pipeline/results/cost_icies_reproduction.csv` |
| 10 | "81%": share of item-split test orders that also appear in train = 0.809 (calibration part 0.8155) | `clean_pipeline/results/split_summary.csv` (`share_orders_also_in_train`) |
| 10 | "0.65k": robust rule minus nominal rule on DataCo at review cost 0 = -654.3 (98 of 224 significant losses) | `clean_pipeline_olist/results/robust/h2h_robust.csv` |

## Sentences in your sections that these results would change (not edited)

1. `04_method.tex`, line 4 ("Both the order and the temporal split use 70% of orders ..."): true for the order split; the DataCo temporal split cuts rows at an order boundary (rows 70 / 10 / 20%, orders 64 / 9 / 27%). Olist: rows = orders. Proposed: "The order split uses 70/10/20% of orders; the temporal split uses the earliest 70% of rows for training, the next 10% for calibration and the last 20% for testing, cut at order boundaries."
2. `04_method.tex`, line 67 ("estimated with 200 runs per query"): the sample is 200 runs x 285 days = 57,000 days on DataCo (19,200 on Olist). Proposed: "estimated from 200 simulated runs of 285 days per query (96 days on Olist)".
3. `01_introduction.tex`, line 5: `singh2026` does not assume a reliable reviewer (it models a constant human error rate; its limitations section names the constant rate); only `muric2026` assumes a perfect reviewer (its p. 2 and p. 7). Proposed: cite `muric2026` for the perfect reviewer and `singh2026` as an example of a constant error rate that does not depend on workload.
4. `00_front.tex` line 12, `01_introduction.tex` lines 19 and 20, `05_results.tex` lines 29, 36 and 42, `07_conclusion.tex` line 3 ("FIFO was worse than no review in 132 of 168 settings"): true under the backlog definition of the load (accuracy falls for every review on an overloaded day). If the accuracy depends on the number of reviews done that day (step 6), FIFO never degrades on DataCo and beats no review by 1.3k to 2.5k; the rule still beats FIFO by 2.5k to 3.0k with intervals above zero. The 132 split by acc_0: all 84 settings with acc_0 = 0.90 and 48 of 84 with acc_0 = 0.95. Proposed addition: "(under the definition of load by the backlog; if accuracy depends only on the reviews actually done, FIFO is not worse than no review, and the rule still beats it by 2.5k to 3.0k)".
5. `05_results.tex`, line 38 ("It beats no review in all 224 settings on both datasets"): holds at the reference cost model; with MEDIUM interventions at factor 0.6 the rule beats no review in 168 of 224 DataCo settings and ties in 56 (never loses). On the Olist random forest the rule beats no review in 168 of 224 and ties in 56.
6. `05_results.tex`, line 38 ("on Olist ... ties with them in most settings"), checked with the random forest: rule vs FIFO 14 significant losses and vs top-C uncertain 28 significant losses of 224, so for the random forest "never loses significantly" does not hold. Affects the abstract (`00_front.tex`, line 12), `01_introduction.tex`, line 20, `06_discussion.tex`, line 6 and `07_conclusion.tex`, line 3 if they state it for every model.
7. Calibration near the thresholds (`06_discussion.tex`): in the 0.50 to 0.55 bin the prior-shift model is further from the observed rate (+0.135, n = 169) than the raw model (+0.079, n = 66); in the +-0.05 windows around 0.50 and 0.75 prior-shift is closer (0.002 and 0.004 against 0.081 and 0.023).

---

# Number check, sixth pass (new lines in 05_results and 08_declarations)

No mismatch. Shipping-mode rule 0.727 [0.720, 0.735] against LightGBM 0.726 [0.717, 0.735] (temporal, set A) and 0.766 for set B (`tables/T1b.tex`, `tables/T1.tex`); note that the rule's PR-AUC (0.745) is lower than LightGBM's (0.792). Robust rule on Olist at review cost 5: loses to the nominal rule in 138 and to FIFO in 48 of 224 settings (`clean_pipeline_olist/results/robust/h2h_robust.csv`, `tables/T_robust.tex`). Figure 2 (F4) is now item level; its ECE recomputed from the plotted data is 0.0363 (raw) and 0.0069 (prior-shift), equal to Table 4. Table B4 note: DataCo load 0.5, 12.3 (class-weighted, set A, Table 7) against 13.9 (mean of four cells); set B gives 15.6 (generated from `partT3_results.csv.gz`). Citation keys `olist2018` and `vandongen2019` exist in `refs.bib` (36 entries).

---

# Number check, fifth pass (changed lines only: 00_front, 01, 04, 05, 06, 07)

Your text was not edited. All eight points of the fourth pass are resolved; no mismatch remains. Checked: 88 tests = 85 (one pytest process over `clean_pipeline/tests`, `paper/tests`, `clean_pipeline_olist/tests`) + 3 (`bpic2019_feasibility/tests`); planning ranges 3.2k-14.1k and 0.3k-9.3k (`T4.tex`, reference reviewer, set A) and 1.7k-18.3k and 0.1k-13.3k over 224 settings (`GENERALISATION.md`); Olist plain model after prior-shift escalates 0.0%, other corrections 7.9%, 10.4% and 10.4%, all losing money (`T2o.tex`); 0.989 (`q2_models_secondary_proxy.csv`); 18 cost combinations x 2 loads = 36 cells, 27 / 9 / 18 / 12 (`T_sens.csv`); review counts: Olist max 1.64%, DataCo max 4.88%, 10 of 16 within 2% (`T5b.tex`, `T5o_val.tex`); "never lost significantly" (`T_h2h.tex`: 0 significant losses on both datasets).

---

# Number check, fourth pass (Task 11: all section files 00 to 07, plus 08 and the appendix)

Your text was not edited. Every number in the section files was compared with the generated tables in `tables/` (which are built from the result files) and, where a claim is not in a table, with the result files named below. Result: **10 points listed (items 1-7 and 10 need your decision or a wording change; item 8 matches; item 9 is a build note), everything else matches** (list of matches at the end).

## Mismatches and scope problems

| # | File, line | Your number or wording | Correct value | Source |
|---|---|---|---|---|
| 1 | `05_results.tex`, RQ3, planning paragraph | DataCo "promises 3.2k to 14.1k more ... loses 0.3k to 9.3k" next to Olist "0.03k to 5.36k" | The two sides use different scopes. DataCo 3.2k-14.1k and 0.3k-9.3k are the range of Table 4 (reference reviewer, feature set A). Olist 0.03k-5.36k is the range over all 224 settings. Over the same 224 settings DataCo is optimism 1.70k-18.31k and planning gap 0.10k-13.31k; on the Table 4o scope Olist optimism is 0.6k-3.9k. | `tables/T4.tex`, `tables/olist/T4o.tex`, `clean_pipeline_olist/GENERALISATION.md` line 19 |
| 2 | `05_results.tex`, RQ2, Olist paragraph | "the calibrated plain model escalates no order" | True only for the prior-shift correction (0.0% escalated, value -0.0). Platt, isotonic and Venn-Abers on the plain model escalate 7.9%, 10.4% and 10.4% of orders and lose 15.2k, 19.8k and 19.9k. | `tables/olist/T2o.tex` |
| 3 | `05_results.tex`, RQ5 | "0.990 for price or quantity corrections" | 0.989 (odds ratio 0.9895, CI [0.796, 1.230]); the table prints 0.989 | `bpic2019_feasibility/results/q2_models_secondary_proxy.csv`, `tables/T_bpic.tex` |
| 4 | `05_results.tex` RQ3 and `06_discussion.tex` (construct validity) | "36 cost combinations" | The grid has 18 cost combinations (3 late costs x 3 intervention costs x 2 MEDIUM factors), each at 2 loads. The counts (27 of 36, 18 and 12 of 36) are correct per combination and load. | `paper/results_extra/T_sens.csv` (prior-shift rows: 36; rule beats all four in 27; FIFO worse than no review in 18, better in 12) |
| 5 | `06_discussion.tex` (verification) | "the rule's review counts differ by 2-5%" | DataCo: mean -1.65%, maximum 4.88%, and only 10 of 16 configurations agree within the 2% tolerance. Olist: maximum 1.64%, all 16 agree. The "2-5%" is the DataCo range. | `tables/T5b.tex`, `tables/olist/T5o_val.tex` |
| 6 | `00_front.tex` and `01_introduction.tex` | "moved 8-16% of orders from review to expediting" together with "without changing the review share" | In the pipeline MEDIUM and HIGH both count as review (review share = MEDIUM + HIGH), so the 7.7-16.4 points move from MEDIUM (review without automatic intervention) to HIGH (expedite). The review share stays at 35.1% -> 35.5%. The wording "from review to expediting" reads as a change in review share. | `tables/T2b.tex`, `clean_pipeline/RESULTS.md` |
| 7 | `07_conclusion.tex` | "never lost to any alternative" | The abstract and introduction say "never lost significantly". The robust rule does lose significantly to the nominal rule in 98 of 224 DataCo settings; the plain rule never loses significantly. | `clean_pipeline_olist/results/robust/h2h_robust.csv`, `tables/olist/T_h2h.tex` |
| 8 | `04_method.tex`, last paragraph and `01_introduction.tex` | "85 automated tests" | **Matches**: one pytest process over `clean_pipeline/tests`, `paper/tests` and `clean_pipeline_olist/tests` gives 85 passed (138 s). The BPIC loader and analysis have 3 more tests in their own environment (`bpic2019_feasibility/tests`), so 88 in total if you count them. | `pytest` run in this task |
| 9 | Float placement (not a number) | `tab:olist-auc`, `tab:olist-strategies`, `tab:olist-verification` are cited in the main text | They were defined only in `supplement.tex`, so the main document had undefined references. I added `T1o`, `T3o`, `T5o` to the end of `appendix_additional.tex` so that they resolve; they are therefore also in the supplement. Remove them from the appendix if you prefer the supplement only (then the three citations need "Supplementary"). | `sections/appendix_additional.tex` |
| 10 | `05_results.tex`, RQ4, game | "The simple rule therefore leaves nothing to gain from a more complex controller under the model" | Holds for the reduced game (4 order classes, 6 backlog levels, 8 day types, expectation abstraction); the discussion states this limit, the abstract and conclusion ("equals the exact optimum of a synthesized routing game") do not. | `clean_pipeline/verification/GAME.md` |

## Numbers that match

Abstract and introduction: 55% and 7% late (54.83%, 6.77%); 8-16% (7.7-16.4 points, CI above zero in all eight cells); 96% reviewed on Olist (95.8%); 1,792 comparisons (224 settings x 4 alternatives x 2 datasets); 132 of 168; robust rule never below no review at 0.10 (0 of 168 on both datasets); P2 and P3 only for the rules.
RQ1: 0.726-0.735; 0.800 [0.794, 0.805], 0.769, 0.766; 81% (80.9% of item-split test orders also in train); Olist 7.8% to 3.5%; 0.783 [0.770, 0.795] and 0.677 [0.658, 0.694]; 0.614, 0.690, 0.700.
RQ2: ECE 0.0083, 0.0363, 0.0069, 0.0441; gaps 8.1, 0.2, 0.4, 3.4; review share 35.1% and 35.5%; MEDIUM 14.7% to 4.5%; expedite 20.4% to 31.1%; value 64.9k [59.9, 70.2] to 131.1k [124.8, 138.0]; plain 130.6k; Olist ECE 0.3985, 95.8%, 79.7%, 161.5k, 6-19%, 12-35k, -35.3k, -12.2k.
RQ3: 133.6k and 131.1k; 126.9k and 124.1k; 133.3k at load 2.0; 12.3 to 2.6 reviews per day; Olist -35.3k, -13.7k, -13.6k, 26.1 per day; h2h counts 224, 68, 90; 27, 9, 18 and 12; 131.1k and 104.1k at review cost 5; Olist 26.1 per day at cost 5.
RQ4: game values 509,963 / 508,041 / 499,900 / 498,910, queue 20 against C = 22; 17.8% and 30.5%; 98 of 224; 0.65k; 22 of 168; queues 50, 69, 103, 185; P4' counts 8, 4, 0 of 8; 13-42% and 68-87% harmful days; 48 of 48 configurations per dataset.
RQ5: 607 and 109 users; 0.997 [0.906, 1.098]; 0.969; 0.909; 0.906; upper limit about +10%.
Case and method: 180,519 items, 98,977 late, 54.83%; 96,470 orders; 7.8%, 5.9%, 3.5%; 96 days (95 days between first and last test order, counted inclusively); 285 days; 35.10%, 3.40%, 0.679 and 0.767, 99.6%, 13.2%, 12.7%, 3.42%; tau_H = 10 / (100 x 0.4) = 0.25; 1,000 bootstraps; 200 SMC runs per query.
Discussion: -0.8k to +1.7k and about 66k (T_sens.csv, MEDIUM factor 0.6 against 1.0, load 1).

---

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
