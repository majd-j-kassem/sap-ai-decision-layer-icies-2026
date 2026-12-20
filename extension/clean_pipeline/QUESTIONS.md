# Open questions

Each item names the default the pipeline uses so the run is not blocked. Every default is a one-line change in `config.yaml`;
none of them touches code. Please answer or overrule; I will then re-run.

**Q1. Profit columns.** `Benefit per order`, `Order Profit Per Order`, `Order Item Profit Ratio` are marked *not known at order time*
(realised profit, which needs cost data). If your SAP system knows the cost at order time they are legitimate features.
Default: excluded (`columns:` entries, `known: no`).

**Q2. Scheduled lead time and order status.** `Days for shipment (scheduled)` is treated as known at order time (it is a function
of the shipping mode in this data). `Order Status` is treated as an outcome (set after the order). Default: as stated.

**Q3. "17.5% → 30.9%" (ANSWERED).** It is the HIGH/expedite share (p ≥ 0.75) of the class-weighted model before and after prior-shift correction, in
`empirical_data_modeling`; review load there is 34.9% → 35.5%. Task 2 reproduces all six course-study indicators to rounding (see `RESULTS_TASK2.md`, A.4).

**Q4. Customer-level leakage.** The `order` split groups by Order Id as requested, but one customer can have orders in train and test
(`Customer Id` is excluded as a feature). Do you also want a split grouped by customer? Default: no.

**Q5. Item split.** Its test rows are exactly the ICIES test rows (same stratified call, `random_state=42`). The calibration part is
carved out of the ICIES training part, so the item-split training part is 70% of the data, not 80%. Default: as stated.

**Q6. Feature set B.** All columns with `known: yes` and `role: feature` (27 columns after the date parts). High-cardinality categoricals
(city, state, product) are one-hot encoded with categories below `preprocessing.ohe_min_frequency` pooled. `order_year` is deliberately
not derived because it cannot generalise across a temporal split. Default: as stated.

**Q7. Bootstrap scope.** Intervals resample test *orders* only; models and calibrators are not refitted per replicate, so the
intervals measure test-sampling uncertainty, not training variability. Do you want a refit-based interval (much slower)? Default: no.

**Q8. Cost realism.** The cost model is reused unchanged from scripts 26/27 (HIGH residual factor 0.60 assumed, MEDIUM gets no
reduction). I report an *expected* saving (from predicted p, as ICIES) and a *realised* one (observed outcome in place of p). Whether
to intervene on MEDIUM at all is a design decision I left alone. Default: as ICIES.

**Q9. Class weights.** All learned models are reported with and without `class_weight="balanced"`; the main figures use LightGBM in both
variants (`main_models`). Which variant is the paper's primary model? Default: no choice made.

## Task 2

**Q10. Unit of review.** The simulation treats one *order item* (one dataset row) as one review. Orders have several items, but label and shipping mode are constant within an order. Should capacity count orders instead? Default: items.

**Q11. Over-capacity default.** Both `auto` (band action) and `unreviewed` (no intervention) are reported. The papers/literature convention is unclear; which is the main case? Default: `auto` as reference.

**Q12. Selection rule.** `fifo` (first arrivals reviewed) is the reference; `topC` is the capacity-aware rule from the task. Under `auto`, top-C by probability reviews the orders where review adds least; I did not add an uncertainty-based rule (new method, not requested). Do you want it?

**Q13. MEDIUM residual factor.** The existing cost model gives MEDIUM no cost reduction, so every MEDIUM intervention loses money. I also report an `equal_effect` variant (MEDIUM factor 0.60 = HIGH). Which is the paper's cost model? Default: `existing`.

**Q14. Reference reviewer and handoff policies.** Reference = acc_0 0.95, acc_min 0.70, k 0.10, load 1.5, auto, fifo. The policies exported to `verification_inputs.json` follow from it; please confirm or give the policies to verify.

## Task 3

Decisions taken from your answers: Q10 → unit = order (an order's p = mean of its items' calibrated p); Q11 → `auto` is the main over-capacity scenario, `unreviewed` secondary; Q12 → implemented (value-of-review rule, `src/vor.py`); policies to verify = fixed 0.50/0.75, ICIES 0.30/0.70, value-of-review rule.

**Q15. Load definition for the rule.** The text says to recompute load from the planned number of reviews n. With n ≤ C, load n/C ≤ 1, so acc(ℓ) = acc_0 always and k, acc_min have no effect on the rule. The main scenario therefore keeps the task-2 definition (load = escalated backlog / C, the same for every strategy, so comparisons are paired and fair); the planned-load version is reported as a secondary scenario. Default: backlog.

**Q16. Cost-weighted value vs. confidence.** The rule uses the cost model: V = a(1−p)·CI − (1−a)·p·G_b for an order that would otherwise get the intervention (G_b = CL(1−f_b) − CI). Only when G_b = CI does it reduce to "review iff accuracy > max(p, 1−p)" (the unit tests use that symmetric case). With the existing costs HIGH has G = 30 > CI = 10, so the rule demands a more accurate reviewer than the confidence rule, and MEDIUM (G = −10) is always worth reviewing. Default: cost-weighted.

**Q17. Calibration of policy (2).** ICIES used uncalibrated probabilities with 0.30/0.70, so policy (2) is exported with `none`; policies (1) and (3) use the main calibration (prior-shift for the class-weighted model, none for the unweighted one). Default: as stated.

**Q18. Cost per order.** The cost model (late 100, intervention 10) is applied per order, not per item as in ICIES scripts 26/27, so savings are not comparable in absolute size with task 2 (items). Default: per order.

## Task 5 (paper tables and figures)

**Q19. Unit of T1 and T2.** You asked for orders everywhere. T1 (AUC) and T2 (calibration, bands, ECE) come from tasks 1 and 2, which score item rows and bootstrap whole orders; only the temporal split has cached predictions, and T3/T4/T5/F2/F3/F5 are order level. An order-level T1/T2 for the order and item splits needs one more fit of those splits (a few minutes for LightGBM). The tables say "item rows, order-grouped CIs" in their notes. Do you want the refit?

**Q20. Template.** `interact.cls` (Taylor & Francis Interact) is not installed and could not be downloaded from here, so `main.tex` uses plain `article` with `natbib` (`apalike`). Switching later means changing the first lines of `main.tex`; the tables and figures are template independent. Please drop the template files into `extension/paper/` if you want me to switch.

**Q21. Value column of T2.** The review value (cost saving) exists only for the temporal split and for the calibrations in the task-3 grid (none, prior-shift for the class-weighted model), so the other cells show "--".

**Q22. Reference style.** `main.tex` uses the Interact class with the sample's natbib setup and `\bibliographystyle{apalike}`; the T&F APA `.bst` was not supplied and `apacite` is not installed. Please send the journal's `.bst` if it differs. Table `tab:planning-gap` (T4) was renamed from `tab:gap` because the related-work table already uses `tab:gap`. The wide related-work table (`tab:gap`) overflows the Interact text width by 142 pt; it is your text, so I left it.

## Q (Task 10, Part C): synthesised routing strategy: what was and was not done
- The first attempt (full model: 8 classes, 285 days, queue and value in the state space) was killed by the OOM killer (exit 137) and took the editor down. Cause (my reading, not tested): the TIGA state space contained the day counter, the arrival table index and the value counters.
- Second attempt, reduced model, memory capped at 6 GB with `systemd-run --user --scope -p MemoryMax=6G timeout 30m`: 4 order classes, 8 day types (quantile days), 6 backlog levels, horizon one day, 10 Q-learning iterations. It finished in under 1 second with negligible memory. `verification/game/` holds the model, queries, verifyta output and the saved strategy.
- Result: the safety strategy `control: A[] qlen <= C` exists. The learned strategy (value under it 477.8k +- 62.8k milli cost units per day, mean over the 8 day types) is NOT distinguishable from a random safe controller (502.7k +- 64.5k) or from no review (536.7k +- 75.4k; exact 498.9k). The exact optimum (enumeration, `verification/game_exact.py`) is 510.0k and equals the nominal value-of-review rule in all 8 day types.
- Not done: (C.3) evaluation of the synthesised strategy in the Python simulation on the real test period, and (C.4) the interpretable table class x backlog -> action. The saved strategy is a regression tree on (class, backlog level) from a 10-iteration run that did not beat the baselines, so exporting it as a policy would not be meaningful. Decision for you: (a) accept that the reduced game only confirms "rule = optimum" under the model's expectation abstraction, or (b) allow a longer learning budget on the reduced model (cheap: seconds) before judging the learner.

**Answered (task 10 decisions):** accept that the value-of-review rule equals the exact optimum under the expectation abstraction; no longer learning budget. One per-day-type table: `verification/GAME.md` (exact optimum, nominal rule, exact no review, learned strategy, random safe controller). A safe strategy for queue <= C exists. The two no-review numbers are reconciled there (sampling noise of the random day draw).
