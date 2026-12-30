"""Tests for the pure helpers of benchmarks/credible (skipped without pandas/sklearn)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pandas")
pytest.importorskip("sklearn")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "credible"))

import analyze  # noqa: E402
import datasets as ds  # noqa: E402


def test_labels_to_reach_interpolates():
    n = np.array([10, 60, 110])
    curve = np.array([0.2, 0.4, 0.6])
    assert analyze.labels_to_reach(n, curve, 0.5) == pytest.approx(85.0)
    assert analyze.labels_to_reach(n, curve, 0.1) == 10.0
    assert np.isnan(analyze.labels_to_reach(n, curve, 0.9))


def test_bootstrap_ci_brackets_the_mean_and_is_tight_for_constants():
    rng = np.random.default_rng(0)
    values = np.random.default_rng(1).normal(0.05, 0.01, size=20)
    lo, hi = analyze.boot_ci(values, rng)
    assert lo < values.mean() < hi
    lo, hi = analyze.boot_ci(np.full(20, 0.3), rng)
    assert lo == pytest.approx(0.3) and hi == pytest.approx(0.3)


def test_hypothesis_flags_follow_the_ci_not_the_mean():
    rng = np.random.default_rng(0)
    noise = np.random.default_rng(2).normal(0, 0.05, size=20)
    auc = {
        "random": np.full(20, 0.5) + noise,
        "valora_strong": 0.501 + np.random.default_rng(3).normal(0, 0.05, 20),
        "valora_weak": np.full(20, 0.45),
        "uncertainty": np.full(20, 0.4),
        "proxy_unc_strong": np.full(20, 0.4),
        "proxy_unc_weak": np.full(20, 0.5),
    }
    res = analyze.hypotheses({"toy": auc}, rng)
    assert res["H1"]["toy"]["supported"] is False  # tiny noisy gain: CI contains 0
    assert res["H2"]["toy"]["supported"] is False  # uncertainty improves with the weak proxy
    assert res["H3"]["toy"]["supported"] is True


def test_every_published_result_has_paired_draws_and_a_shared_seed_point():
    root = Path(__file__).resolve().parents[1] / "benchmarks" / "credible" / "results"
    files = sorted(root.glob("*/draw*.json"))
    if not files:
        pytest.skip("results not present")
    by_ds: dict[str, list] = {}
    for f in files:
        d = json.loads(f.read_text())
        by_ds.setdefault(d["dataset"], []).append(d)
    assert set(by_ds) == set(ds.NAMES)
    for name, draws in by_ds.items():
        assert len(draws) >= 20, name
        for d in draws:
            starts = {round(c[0], 12) for c in d["curves"].values()}
            assert len(starts) == 1, "all strategies must start from the same seed model"


def test_datasets_exclude_tuning_data_and_declare_licences():
    assert "massive" not in " ".join(ds.NAMES).lower()
    assert set(ds.LICENSES) == set(ds.NAMES) == set(ds.LANGS)
    assert sum(1 for n in ds.NAMES if ds.LANGS[n] == "fr") >= 2
    assert len(ds.NAMES) >= 4
