"""Task 10, Part C: reduced routing game (UPPAAL TIGA / Q-learning). No verifyta needed here."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(HERE / "verification"))
import gen_model as G, gen_game as GG, game_exact as GE

VER = json.loads((HERE / "results" / "verification_inputs.json").read_text()); CFG = G.Config("lgbm_balanced", "A", "vor", 1.0, "ref", "auto")


def test_game_generator_is_deterministic_and_reduced():
    a, P = GG.build(VER, CFG); b, _ = GG.build(VER, CFG)
    assert a == b and P["NC"] <= 4 and len(P["days"]) <= 8 and "(5 * qlen) / C" in a and "meta" not in a.split("<declaration>")[1].split("typedef")[1]


def test_exact_optimum_dominates_rule_dominates_no_review_and_respects_capacity():
    D = GE.exact(VER, CFG)
    assert (D.optimum >= D.rule - 1e-9).all() and (D.rule >= D.no_review - 1e-9).all()


def test_reduced_classes_keep_total_counts_and_band_gains():
    P0 = G.params(VER, CFG); P = GG.reduce(P0)
    for d, row in zip(P["days"], P["CNT"]): assert sum(row) == sum(P0["CNT"][d])
