# Formal requirements (specification verification, V-model phase 1)

Each key requirement is stated in three linked forms: **EARS** (structured natural language, L02b), **temporal logic**
(LTL for inevitability/safety, CTL for possibility; L06/L07) or a **contract** (pre/post-condition on a function), and is
bound to the evidence that checks it. Evidence status is taken from executed runs (`results/`), never asserted.
Notation: `G` always, `F` eventually, `AG/EF` CTL; `exec` = phase in {EXECUTING, EXECUTED, EXEC_FAILED}.
"SPIN" = `model/spin/hitl.pml` (author's machine, `results/spin_results.txt`); "Py" = `model/hitl_model.py`;
agreement of both tools: `results/spin_vs_python.md` (20/20 cells).

| ID | Matrix | EARS | Formal form | Evidence (executed) |
|---|---|---|---|---|
| FR-01 Gate | R-HITL-01 | While the risk level is MEDIUM or HIGH, the system shall not execute the SAP action until a reviewer has approved or overridden it. | LTL `G((exec ∧ risk≠LOW) → (dec=approve ∨ dec=override))`; CTL `AG(...)` | SPIN p1 holds (with/without fairness); Py P1 holds; faults `BYPASS`, `REJECT_EXEC` violate it in both tools |
| FR-02 Reject | R-HITL-02 | If a reviewer rejects a decision, the system shall not execute it. | LTL `G(dec=reject → ¬exec)` | SPIN p2, Py P2 hold. Non-atomic bypass **violates** it (check-then-act race): SPIN trace + Py `mutant_bypass_nonatomic`; atomic bypass does not |
| FR-03 Resolution | R-HITL-03 | While a decision is pending review, the system shall eventually resolve it. | LTL `G(pending → F ¬pending)` under weak fairness of the reviewer | SPIN p4: holds with `-f`, **violated without** (scheduler starves reviewer); Py agrees |
| FR-03b SLA (proposed) | new | If no review decision arrives within T, the system shall escalate the decision. | LTL `G(pending → F(¬pending))` assuming only a fair timer; timed form `G(pending → F≤T ¬pending)` | Py `spec_sla`: holds with fairness on the timer only; the spec has **no** timeout event (completeness gap, `results/formal_checks.md` D). **Timed form checked** with digital clocks (`formal/timed_sla.py`, T=2,4,8): holds with an urgent timer; violated by a late timer (T+2) and by no timer. Also checked in **UPPAAL 5.0.0** (author's machine, `results/uppaal_results.txt`, models `formal/uppaal/`): 9/9 runs match the prediction recorded in advance; Q1 agrees with the digital-clock check in every cell (3 tools) |
| FR-04 Termination | R-SIM-01 | When execution starts, the system shall reach a terminal phase (executed, escalated or closed). | LTL `G(executing → F terminal)` under weak fairness (all processes) | SPIN p5 holds with `-f`; `UNBOUNDED` retries violate it; Py: needs *strong* fairness of `sim_ok` for unbounded retries (P5c) |
| FR-05 Possibility | R-HITL-09 | The flow shall always be able to finish; each risk level shall have a success path; a reject path shall exist. | CTL `AG EF terminal`; `EF(EXECUTED ∧ risk=r)`; `EF(CLOSED ∧ reject)` | Py CTL: all hold on spec; **also hold on the unbounded-retry mutant** (CTL cannot see the livelock: inevitability needs LTL + fairness); the reject-path check fails on `mutant_reject` (non-vacuity of FR-02) |
| FR-06 Classifier | R-RISK-01/02/04 | The classifier shall map every probability p∈[0,1] to exactly one level, monotonically, with inclusive lower thresholds 0.50 and 0.75, and shall reject invalid p. | Contract: `pre p∈[0,1]∧p≠NaN`; `post band(p)=HIGH if p≥0.75, MEDIUM if 0.50≤p<0.75, else LOW` | Exhaustive over all equivalence classes (breakpoints ±1 ulp): paper s12, API, s27: total/monotone hold; invalid input **not rejected** (NaN→LOW, 1.5→HIGH); fixed policy rejects |
| FR-07 One policy | R-RISK-03 | All components shall use one risk policy. | Equivalence `∀p: band_c(p) = band_canonical(p)` | Exact check: API and scripts 26–28 (0.30/0.70) differ from paper policy on [0.30,0.50) and [0.70,0.75); canonical policy equivalent to paper. Real data: served model + served policy review rate 99.65 % vs 35.10 % |
| FR-08 Economics | R-ECON-01/02 | The system shall compute decision cost per band (HIGH: 0.6·p·C_L + C_I) and a saving iff C_I < 0.4·p·C_L. | Contract on `economic_impact`: `saving = p·C_L − cost`, `break-even C_I = 0.4·p·C_L` | Hand-computed oracle (p=0.9556), 3 implementations compared; arithmetic of break-even reproduced |
| FR-09 Audit | R-AUD-01 | When a decision is executed, the system shall store a record with p, risk, action, reviewer decision, outcome, C_baseline, C_decision. | Contract `post: record ⊇ D_i fields` | Original: **FAIL** (static review: `baseline_cost`/`decision_cost` absent from the 14 keys of `create_audit_record`). Local fix `create_audit_record_fixed` (executable, costs from the single economic model, checked against the hand oracle): PASS. Adoption is the author's decision |
| FR-10 Evaluated = served | R-DATA-02, R-VAL-01, R-HITL-10 | The model that produces the policy outcomes shall be the model that was evaluated; band rates and review load shall reproduce the reported figures. | Statistical contract: `params(served)=params(evaluated)`, `ECE10 ≤ 0.05`, `|review_rate − 35.10 %| ≤ 1 pp`, pooled band rates | Author's real run: ECE 0.0367 **holds**; HITL 35.10 % **reproduces**; served model ≠ evaluated (class_weight, trees, AUC +0.0136) **violated**; MEDIUM 67.89 % was an unweighted mean (pooled 76.70 %) |

## Consistency and completeness (L02b)
* **Consistency (conjunction satisfiable):** FR-01..FR-05 are jointly satisfied by the spec model (58 states): a witness. **Cross-artifact
  inconsistency** is detected mechanically: FR-07 (two threshold sets, exact disagreement 0.25 of the p-range).
* **Completeness:** the transition relation handles approve/override/reject, success/failure/retry/escalate, but **not reviewer
  silence beyond waiting** (`reviewer_timeout` unhandled in PENDING) → proposed FR-03b. The spec also says nothing about a second
  reviewer decision, or about changing the risk level after classification.
* **Testability:** each FR names an executable check; FR-03b's timed form is checked only in a discrete-time, one-clock model (not a timed-automata tool).

## Why two logics (CTL vs LTL) matters here
CTL states *possibility* (a success path exists) and cannot express fairness-dependent *inevitability*. The unbounded-retry fault
is invisible to every CTL property above but is caught by the LTL property under weak fairness (SPIN p5): the discussion point for L07.

## FR-11 Workload vs. economic objective (specification consistency)
- FR-11a (workload, R-HITL-10): review share = 35.1 % +/- 1 pp (thresholds 0.50 / 0.75).
- FR-11b (economics): layer saving > 0 under the assumed cost model. Holds only for C_I < 18.56 (C_L = 100, HIGH residual 0.6, MEDIUM no reduction).
- FR-11c (optimality, NOT stated by the paper): saving is maximal among threshold policies.
- Result (`formal/fr11_workload_vs_cost.py` -> `results/fr11_consistency.json`): FR-11a and FR-11b are jointly satisfiable (witness: the layer, C_I in [1,18]); FR-11a and FR-11c are inconsistent at C_I = 10 (cost-optimal rule reviews 99.87 % of orders). Thresholds are therefore a workload compromise, not derived from the cost model.
- Caveat: inputs are constants recorded from the author's runs (d16_saving_checks.py); no reviewer-time cost; effectiveness 0.6 assumed constant.
