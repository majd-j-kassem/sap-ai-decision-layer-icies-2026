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
