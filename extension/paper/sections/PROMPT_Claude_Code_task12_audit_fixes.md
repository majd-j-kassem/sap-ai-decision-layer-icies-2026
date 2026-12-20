# Task 12 — Fixes from the independent audit (code, tables, bibliography)

Context: an independent audit of `extension/paper` found 2 blockers, 11 major and 24 minor issues. The prose fixes are ALREADY DONE in `sections/00_front.tex` to `07_conclusion.tex` (updated 20 Dec 2026). Do NOT rewrite those files. If one of your results below contradicts a sentence there, do not edit it: list the sentence and your proposed replacement in your report.

Work on branch `journal-extension`. Commit after each numbered step. Run the tests after each step.

## 1. Bibliography (`refs.bib`, and keep `sections/refs_part1.bib` identical)
- `lykouris2024`: change to `@misc`, add `howpublished = {arXiv:2402.12237}`.
- `imdahl2025`: Production and Operations Management, 35(4):1520--1538, year 2026.
- `millard2025`: update to the current arXiv record 2509.24608. Copy the title and the four authors exactly from arxiv.org/abs/2509.24608.
- `majlatow2025`: add issue 14 and the DOI. Add pages to `mozannar2020`, `guo2017`, `madras2018`, `sahoo2021`, `vovk2014`, `nakatumba2010`. Add volume 8, pages 2293--2303 to `vaccaro2024`, and the DOI to `vandengoorbergh2022`. Take every value from the publisher page and do not guess.
- `kassem2026icies`: remove the `note` that prints "VERIFY …". Use `note = {to appear}` until the proceedings are out.
- Delete the comment line 1 of `refs.bib`.
- Protect capitals with braces: DataCo, Olist, Venn--Abers, SHAP, BPI Challenge.
- `muric2026`, `singh2026`: open the full texts and report whether each one assumes that the reviewer's decision is correct. Quote the sentence and page. Do not edit the text yourself.

## 2. Split sizes (audit m16)
For both datasets and every split, give the rows, orders and days of the train, calibration and test parts. State whether 70/10/20 refers to orders or to rows. Put this in a small supplementary table, and report the numbers to me.

## 3. UPPAAL sample size (audit m4)
The paper says "P4 and P5 are estimated with 200 runs per query", but the reported values are not multiples of 0.5%. Report the real sample (runs × days per run). Add 95% CIs (Clopper–Pearson) for P4 and P5 to Tables T5a and T5o, with one decimal at most.

## 4. FIFO harm split by k and acc0 (audit 3.3)
The paper says "FIFO significantly worse than no review in 132 of 168 loaded DataCo settings". Split the 132 by k (0, 0.05, 0.10, 0.20) and by acc0 (0.90, 0.95). Also report the break-even accuracy for reviewing a HIGH order, acc/(1−acc) > 3p/(1−p), at p = 0.75 and p = 0.90.

## 5. MEDIUM action that works (audit M10, reviewer R2)
- Re-run RQ3 on Olist and DataCo with MEDIUM residual factor 0.6, all other settings as in the main run. Report the no-review value and the rule, FIFO and top-C values at the 4 loads, plus the head-to-head counts.
- Add a "No action" row (value 0) to the Olist strategy table (T3o).

## 6. Accuracy depending on reviews performed (audit M9)
Run a sensitivity analysis where accuracy = acc(|R|/C), with |R| the number of reviews done that day, instead of acc(n_esc/C). For the rule, choose |R| by searching r = 0..C and taking the best expected value. Report the rule, FIFO and no review for the reference reviewer at the 4 loads, on DataCo and Olist. Put it in the supplement.

## 7. Calibration at the thresholds (audit M8)
For the class-weighted DataCo model, raw and prior-shift, report the signed gap (mean p − observed rate) separately in [0.45, 0.50), [0.50, 0.55), [0.70, 0.75) and [0.75, 0.80), with counts. Also report the absolute gap in each ±0.05 window.

## 8. Olist model choice (audit m12)
Run the head-to-head counts (Table T_h2h) for the Olist random forest. Report them.

## 9. BPIC table (audit m18)
- Describe criterion (a) of T_bpic in one sentence that I can add to the method.
- Fix "CI excluding zero" → "CI excluding one".
- Explain why "excluding the five busiest users" leaves 106 users, not 104.
- Give the commit hash and date where the pre-specified criteria were first written.

## 10. Numbers without a table (audit m9)
- `\input` `T_gen_long` in the supplement.
- Add an order-split version of T2b to the supplement (it holds the other half of "7.7–16.4 pp, all eight cells").
- Add the 13.2% and 99.6% values to Table A1 (T6).
- Tell me the source file for "81%" (item-level overlap) and for "0.65k" (robust vs nominal).

## 11. Table generator clean-up (audit n4–n7, n9, m20)
- Remove internal file names (`QUESTIONS.md`, `GENERALISATION.md`, `results_extra/...`) from captions. Write "see the repository" instead.
- Use the same notation everywhere: acc_0/acc_min (not a_0/a_min), "value-of-review rule", "top-$C$".
- Explain how "Share reviewed" in T_h2h_share is averaged, and fix its note about Table 7.
- Define the second ("worst-case") reviewer in the T5a and T_p4prime captions.
- Keep each table in one place only: delete the duplicates of T1o, T3o and T5o from either Appendix B or the supplement, and tell me which.

## 12. Build and check
- Rebuild main.pdf and supplement.pdf.
- Update NUMBER_CHECK.md with every new number.
- Report: page count, any undefined references, the results of steps 2–9 as short tables, and the list of sentences in my sections that your results would change.

Do not convert to the ACM template yet. That comes after co-author review.
