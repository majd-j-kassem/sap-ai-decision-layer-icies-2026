import json, os, subprocess, sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "verification"))
import gen_model as G
import run_verification as RV

VERIFYTA = RV.VERIFYTA
needs_uppaal = pytest.mark.skipif(not Path(VERIFYTA).exists(), reason="verifyta not installed")


def toy(counts, C=5):
    """Two classes (MEDIUM, HIGH); the same table for all three policy labels."""
    cls = [{"band": "MEDIUM", "p_mean": 0.6, "late_rate": 0.6, "n": 10}, {"band": "HIGH", "p_mean": 0.9, "late_rate": 0.9, "n": 10}]
    pols = [{"model": "m", "feature_set": "A", "label": lab, "calibration": "none", "capacity_C_by_load_target": {"1.0": C}, "days": len(counts), "classes": cls, "daily_class_counts": counts}
            for lab in G.POLICY_KEYS.values()]
    return {"policies_to_verify": pols, "cost_model": {"late_cost": 100.0, "intervention_cost": 10.0, "high_residual_factor": 0.6, "medium_residual_factor": 1.0}, "cost_variants": {"existing": 1.0}}


def run_sym(ver, cfg, tmp_path, queries):
    xml, P = G.build(ver, cfg, False)
    (tmp_path / "m.xml").write_text(xml); (tmp_path / "q.q").write_text("\n".join(queries) + "\n")
    out, err = RV.vt([str(tmp_path / "m.xml"), str(tmp_path / "q.q")])
    return [r["verdict"] for r in RV.parse(out)], out + err


def test_generator_is_deterministic_for_the_real_json():
    ver = json.loads((ROOT / "results" / "verification_inputs.json").read_text())
    for pol in ("fixed", "icies", "vor"):
        cfg = G.Config("lgbm_balanced", "A", pol, 1.5, "ref", "auto")
        for smc in (True, False):
            a, _ = G.build(ver, cfg, smc); b, _ = G.build(json.loads(json.dumps(ver)), cfg, smc)
            assert a == b


def test_generator_cli_writes_identical_files_twice(tmp_path):
    for k in (1, 2):
        G.main(["--out", str(tmp_path / f"r{k}"), "--policy", "vor", "--load", "1.5"])
    for f in ("model.xml", "model_symbolic.xml"):
        assert (tmp_path / "r1" / f).read_bytes() == (tmp_path / "r2" / f).read_bytes()


def test_model_parameters_come_from_the_json():
    ver = toy([[1, 2], [2, 1]], C=5)
    _, P = G.build(ver, G.Config("m", "A", "fixed", 1.0, "ref", "auto"), True)
    assert P["C"] == 5 and P["DAYS"] == 2 and P["CNT"] == [[1, 2], [2, 1]] and P["GC"] == [-10, 30] and P["A0"] == 950 and P["AMIN"] == 700 and P["KK"] == 100


@needs_uppaal
@pytest.mark.parametrize("policy", ["fixed", "icies", "vor"])
def test_toy_arrivals_never_above_capacity_queue_bound_is_zero_overflow_and_everything_holds(tmp_path, policy):
    counts = [[1, 2], [2, 1], [0, 3], [2, 2], [1, 0]]               # at most 4 escalated orders per day, C = 5
    cfg = G.Config("m", "A", policy, 1.0, "ref", "unreviewed")
    v, out = run_sym(toy(counts), cfg, tmp_path, ["A[] reviews_today <= C", "A[] overflow <= 0", "A[] R.EOD imply undecided == 0", "A[] qlen <= 4", "A[] qlen <= 3"])
    assert v[0] and v[1] and v[2], out                              # capacity, B = 0 (no overflow), timeliness (queue always drained in time)
    if policy != "vor": assert v[3] and not v[4]                    # smallest queue bound is exactly the largest daily arrival (4)


@needs_uppaal
def test_toy_overload_violates_overflow_and_timeliness_when_unreviewed_but_not_when_auto(tmp_path):
    counts = [[3, 4], [1, 1], [2, 2]]                               # day 0 has 7 escalated orders, C = 5
    qs = ["A[] reviews_today <= C", "A[] overflow <= 0", "A[] overflow <= 2", "A[] overflow <= 1", "A[] R.EOD imply undecided == 0"]
    v, out = run_sym(toy(counts), G.Config("m", "A", "fixed", 1.0, "ref", "unreviewed"), tmp_path, qs)
    assert v == [True, False, True, False, False], out              # capacity still holds; smallest overflow bound is 7 - 5 = 2; unreviewed orders are undecided
    v, out = run_sym(toy(counts), G.Config("m", "A", "fixed", 1.0, "ref", "auto"), tmp_path, qs)
    assert v[0] and not v[1] and v[4], out                          # band action settles the overflow at the end of the day
    v, out = run_sym(toy(counts), G.Config("m", "A", "vor", 1.0, "ref", "unreviewed"), tmp_path, qs)
    assert v[0] and v[1] and v[4], out                              # the value-of-review rule never plans more than C reviews


@needs_uppaal
def test_toy_capacity_is_a_timing_consequence(tmp_path):
    """If the day were one time unit longer, a (C+1)-th review would fit: the verifier must then find the capacity violated."""
    ver = toy([[3, 4]], C=5)
    xml, _ = G.build(ver, G.Config("m", "A", "fixed", 1.0, "ref", "unreviewed"), False)
    bad = xml.replace("const int DL = RT * C + 1;", "const int DL = RT * C + 2;")
    assert bad != xml
    (tmp_path / "m.xml").write_text(bad); (tmp_path / "q.q").write_text("A[] reviews_today <= C\n")
    out, _ = RV.vt([str(tmp_path / "m.xml"), str(tmp_path / "q.q")])
    assert RV.parse(out)[0]["verdict"] is False
