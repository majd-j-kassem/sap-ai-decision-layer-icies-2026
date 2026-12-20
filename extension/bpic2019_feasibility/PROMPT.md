# Task 9: feasibility check — real SAP purchase-to-pay log (BPI Challenge 2019)

Run AFTER task 8. Time box: one working session. Do NOT change the paper or the existing pipelines. New folder `extension/bpic2019_feasibility/`. Same rules: every number from code, tests for the loader, push at the end.

## Goal
Decide go / no-go for adding a third, real ERP case to the paper, which would answer the two main weaknesses: (1) validation on a real ERP workflow, (2) reviewer accuracy assumed instead of measured.

## Data
BPI Challenge 2019 (van Dongen, 4TU, https://doi.org/10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1): SAP purchase-to-pay log, ~1.5M events, 42 activities, case = purchase order item, event attributes include the ERP user. Download it if you can (record URL, size, SHA-256 in PROVENANCE.md); otherwise stop and tell Majd exactly which file to download and where to put it (`extension/data/bpic2019/`, git-ignored).

## Question 1 — is there a decision layer to build?
Decision point: the invoice arrives (`Record Invoice Receipt`). Candidate labels (report base rate and leakage risk for each; use only information available at that moment as features):
- L1 problem invoice: the item later has `Change Price`, `Cancel Invoice Receipt` or a payment block set before clearing;
- L2 slow clearing: time from invoice receipt to `Clear Invoice` above the 80th percentile of its item category;
- L3 any other label you find better, with justification.
For each label fit a quick LightGBM and logistic regression on a temporal split (70/10/20 by invoice-receipt time). Report base rate, AUC with CI, and the main features.

## Question 2 — does human performance degrade with workload?
- Separate human users from batch/system users (report how you decide).
- Error proxy (report each separately): a human-recorded event that is later reversed or corrected on the same item (e.g. `Record Goods Receipt` → `Cancel Goods Receipt`; `Record Invoice Receipt` → `Cancel Invoice Receipt`; quantity or price changed after the user's entry). Report counts.
- Workload of a user: number of events (and of distinct items) that user handled that day; also position within the day (events done before this one that day).
- Model: logistic regression of error on workload with user fixed or random effects, controlling for activity type, item category, vendor size and weekday. Report the slope with CI, the shape (bin the load into deciles and plot error rate with CI), and how many users carry the estimate.
- Robustness: excluding the top-5 users; using distinct items instead of events.

## Go / no-go rule (fixed now)
GO if all hold: (a) one label has base rate 2–40%, no leakage, and AUC ≥ 0.65 [lower CI ≥ 0.62]; (b) the error–load slope is positive with CI excluding zero in the main model and in at least one robustness check; (c) at least 30 human users contribute. Otherwise NO-GO, with the reason.

## Output
`FEASIBILITY.md` (answers, tables, one figure of error rate vs load decile), the verdict, and — only if GO — a short plan for the full case (label, features, how the empirical acc(ℓ) curve replaces the assumed grid, effort estimate). Report back with the verdict first.
