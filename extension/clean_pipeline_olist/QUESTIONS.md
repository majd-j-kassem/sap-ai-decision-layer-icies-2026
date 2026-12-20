# Questions and decisions, Olist study

**Q1 (answered by the author). Policy thresholds.** The 0.50/0.75 thresholds make no sense at a 7% base rate. Main policy: cost-derived thresholds from the same cost model, tau_H = C_I / (C_L (1 - r_H)) = 10 / (100 x 0.4) = 0.25 and tau_M = tau_H / 2 = 0.125 (computed in `olist_data.cost_thresholds` and asserted equal to `policy.main`). Sensitivity (a): thresholds chosen on the calibration part so that the review share is about 35% (as in DataCo); the pair is derived by `run_olist.py` (class-weighted LightGBM, set A, temporal split, prior-shift probabilities, calibration part; tau_H = 2 tau_M) and written to `results/derived_thresholds.json`. Sensitivity (b): 0.50/0.75 for reference (part of the threshold grid in `results/policy_bands.csv` and `cost_savings.csv`).

**Q2 (taken, please confirm). Feature set A.** Olist has no "five ICIES features". Set A = promised delivery days, total price, total freight, customer state, main product category (what any order system knows); set B = all 18 purchase-time columns of the audit (`results/feature_availability.csv`).

**Q3 (taken). Policy (2) in the verification.** In DataCo, policy (2) was the ICIES 0.30/0.70 policy. Olist has no counterpart, so policy (2) is the sensitivity-(a) policy (review share about 35%, calibrated with the main calibration, FIFO review). The three verified policies are: (1) fixed cost-derived thresholds with FIFO review, (2) review-share-35 thresholds with FIFO review, (3) the value-of-review rule on the cost-derived thresholds.

**Q4 (taken). Baseline rule.** The "shipping-mode rule" baseline uses the late rate per customer state (Olist has no shipping mode). The result key stays `shipmode_rule`.

**Q5 (taken, deviation from DataCo, one config switch). Capacity.** In DataCo the capacity C was derived from the queue of the RAW probabilities under the main policy, which equals the calibrated queue within about 1 pp. On Olist the class-weighted model escalates 96% of orders raw and 19% after prior-shift, so a raw-based C would make the calibrated policy run at about 0.2 of the intended load at every load target. `task3.capacity_basis: main_calibration` (default `raw` = unchanged DataCo behaviour) makes the load targets refer to the queue of the main calibrated policy. This is the only change to `extension/clean_pipeline/` (one line in `run_task3.py`); the DataCo results are unchanged (the default is `raw`).

**Q6 (taken). Late rate.** 6.77% of delivered orders are late with the date rule (delivered-to-customer DATE after estimated-delivery DATE), not the 8% quoted in the task; the datetime rule would give a higher rate.

**Q7 (open). Reviewer cost in the value model.** As in DataCo the review itself costs nothing. On Olist, where interventions rarely pay, this makes review look better than it would with a review cost; a review-cost parameter would be a new method and was not added.
