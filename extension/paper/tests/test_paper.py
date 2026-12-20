import re, subprocess, sys
from pathlib import Path
import pandas as pd

P = Path(__file__).resolve().parents[1]
CP = P.parent / "clean_pipeline"
TABLES = ["T1", "T2a", "T2b", "T3", "T4", "T5a", "T5b", "T6", "T_costs", "S1"]


def test_tables_exist_and_clean():
    for t in TABLES:
        s = (P / "tables" / f"{t}.tex").read_text()
        assert "\\toprule" in s and "\\bottomrule" in s, t
        assert not re.search(r"\bnan\b|\binf\b", s, re.I), t


def test_figures_are_pdf():
    for i in range(1, 6):
        b = (P / "figures" / f"F{i}.pdf").read_bytes()
        assert b.startswith(b"%PDF") and len(b) > 2000


def test_t3_matches_csv():
    sys.path.insert(0, str(P))
    import gen_tables as G
    T = pd.read_csv(CP / "results/task3/partT3_results.csv.gz")
    g = G.reviewers(T, "lgbm_plain"); g = g[g.setting == G.REF_SET]
    x = g[(g.strategy == "vor") & (g.load_target == 1.5)].iloc[0]
    txt = (P / "tables/T3.tex").read_text()
    assert G.k(x.saving, x.saving_lo, x.saving_hi) in txt
    assert f"{x.reviews_per_day:.1f}" in txt


def test_p_labels_in_verification():
    t = (P / "tables/T5a.tex").read_text()
    assert "P1 sanity check, holds by the timing abstraction" in t
    assert "P5 environment property, depends only on arrivals and $C$" in t
    v = (CP / "verification/VERIFICATION.md").read_text()
    assert "sanity (holds by the timing abstraction)" in v and "environment property" in v


def test_every_table_has_a_source():
    import json
    src = json.loads((P / "tables/_sources.json").read_text())
    for t in ["T1", "T2a", "T3", "T4", "T5a", "T6"]:
        assert any(k.startswith(t[:2]) for k in src), t


def test_main_inputs_all_assets():
    m = (P / "main.tex").read_text() + "".join(f.read_text() for f in sorted((P / "sections").glob("*.tex")))
    for t in [x for x in TABLES if x != "S1"]:
        assert f"tables/{t}" in m or t == "T6" and "appendix_corrections" in m
    for i in range(1, 6):
        assert f"F{i}.pdf" in m


def test_costs_table_from_config():
    sys.path.insert(0, str(P))
    import gen_tables as G
    c = G.CFG["costs"]; t = (P / "tables/T_costs.tex").read_text()
    assert "tab:costs" in t and f"{c['late_cost']:g}" in t and f"{c['high_residual_factor']:g}" in t
    assert t.count("\\\\") == 7


def test_s1_has_all_columns():
    F = pd.read_csv(CP / "results/feature_availability.csv")
    s = (P / "tables/S1.tex").read_text()
    assert s.count(" \\\\") >= len(F) and "tab:S1" in s


def test_value_cells_have_no_blanks():
    body = (P / "tables/T2b.tex").read_text().split("\\midrule", 1)[1].split("\\bottomrule")[0]
    for line in body.splitlines():
        if line.endswith("\\\\") and "&" in line:
            assert not line.rstrip(" \\").endswith("&"), line
            assert line.count("&") == 8
    assert "--" not in body


def test_units_and_new_tables():
    for f in (P / "tables").glob("*.tex"):
        assert "k\\$" not in f.read_text(), f.name
    assert (P / "tables/T1b.tex").read_text().count("\\\\") >= 32 and (P / "tables/T_sens.tex").exists()
