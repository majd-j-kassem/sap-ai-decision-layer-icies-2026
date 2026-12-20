from pathlib import Path

import numpy as np
import pytest

EXPECTED = ["feature_availability.csv", "feature_sets.csv", "split_summary.csv", "model_metrics.csv", "calibration_ece.csv",
            "reliability_bins.csv", "policy_bands.csv", "escalation_raw_vs_calibrated.csv", "cost_savings.csv",
            "cost_icies_reproduction.csv", "run_manifest.json", "RESULTS.md"]


def test_run_all_small_sample_writes_everything_and_calibrators_never_see_test_rows(tmp_path, cfg, monkeypatch):
    if not (Path(cfg["_dir"]) / cfg["data"]["path"]).resolve().exists(): pytest.skip("dataset not present")
    import run_all
    from src import calibration as C, data as D, splits as SP
    seen = []
    orig = C.Calibrator.fit
    monkeypatch.setattr(C.Calibrator, "fit", lambda self, p, y, ids: (seen.append(np.asarray(ids).copy()), orig(self, p, y, ids))[1])
    out = tmp_path / "results"
    run_all.main(["--smoke", "--out", str(out), "--figures", str(tmp_path / "figures")])
    for f in EXPECTED: assert (out / f).exists(), f
    assert list((tmp_path / "figures").glob("reliability_*.png"))
    # recompute the splits of the smoke sample and check the recorded calibration rows against the test rows
    df = D.load_raw(cfg, n_orders=cfg["smoke"]["n_orders"])
    n_models = 8 * 2 * len(cfg["calibration"]["methods"])
    for k, split in enumerate(("item", "order", "temporal")):
        parts = SP.make_splits(df, cfg, split)
        for ids in seen[k * n_models:(k + 1) * n_models]:
            assert set(ids) == set(parts["cal"]) and not (set(ids) & set(parts["test"]))
    import pandas as pd
    m = pd.read_csv(out / "model_metrics.csv")
    assert m.groupby(["split", "feature_set", "model", "calibration"]).ngroups == 3 * 2 * 8 * 3
    assert (m.ci_lo <= m.value + 1e-9).all() and (m.value <= m.ci_hi + 1e-9).all()
