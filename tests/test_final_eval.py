import numpy as np
import pytest

import config
import final_eval as fe


def test_bootstrap_indices_shared_and_reproducible():
    a, b = fe.bootstrap_indices(50, 10), fe.bootstrap_indices(50, 10)
    assert a.shape == (10, 50) and np.array_equal(a, b) and a.max() < 50


def test_percentile_ci_synthetic():
    rng = np.random.default_rng(0)
    x = rng.normal(5.0, 2.0, 200_000)
    lo, hi = fe.percentile_ci(x)
    assert lo == pytest.approx(5 - 1.96 * 2, abs=0.05)
    assert hi == pytest.approx(5 + 1.96 * 2, abs=0.05)


def test_bootstrap_mean_covers_truth():
    rng = np.random.default_rng(1)
    d = rng.normal(0.3, 1.0, 400)
    idx = fe.bootstrap_indices(400, 1000)
    lo, hi = fe.percentile_ci(d[idx].mean(axis=1))
    assert lo < 0.3 < hi


def test_bayes_threshold():
    assert fe.bayes_threshold(1, 5) == pytest.approx(1 / 6)
    assert fe.bayes_threshold(1, 1) == 0.5
    assert fe.bayes_threshold(1, 10) == pytest.approx(1 / 11)
    assert fe.bayes_threshold() == pytest.approx(config.C_FP / (config.C_FP + config.C_FN))


def test_confusion_cost_by_hand():
    y = np.array([1, 1, 0, 0, 0, 0, 1, 0])
    p = np.array([0.9, 0.1, 0.8, 0.2, 0.1, 0.05, 0.3, 0.6])
    # limiar 0.5: pred = 1,0,1,0,0,0,0,1 -> TP=1, FN=2, FP=2
    r = fe.confusion_cost(y, p, 0.5, 1, 5)
    assert (r["FP"], r["FN"]) == (2, 2)
    assert r["custo"] == pytest.approx((2 + 10) / 8)
    assert r["precisao"] == pytest.approx(1 / 3) and r["recall"] == pytest.approx(1 / 3)
    # limiar 1/6: pred = 1,0,1,1,0,0,1,1 -> TP=2, FP=3, FN=1
    r = fe.confusion_cost(y, p, 1 / 6, 1, 5)
    assert (r["FP"], r["FN"]) == (3, 1) and r["custo"] == pytest.approx(8 / 8)


def test_optimal_threshold_separable():
    y = np.array([0] * 50 + [1] * 50)
    p = np.concatenate([np.linspace(0.01, 0.4, 50), np.linspace(0.6, 0.99, 50)])
    t = fe.optimal_threshold(y, p)
    assert fe.confusion_cost(y, p, t)["custo"] == 0 and 0.4 <= t <= 0.6


def test_ece_perfect_and_bad():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 50_000)
    y = (rng.uniform(0, 1, 50_000) < p).astype(int)
    assert fe.ece_score(y, p) < 0.02
    assert fe.ece_score(y, np.clip(p * 0.2, 0, 1)) > 0.2


def test_calibrators_fit_only_on_given_data():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.01, 0.99, 5000)
    y = (rng.uniform(0, 1, 5000) < p ** 2).astype(int)  # mal calibrado
    for kind in ("platt", "isotonica"):
        f = fe.fit_calibrator(kind, p, y)
        assert fe.ece_score(y, f(p)) < fe.ece_score(y, p)


def test_predictions_aligned_with_labels():
    import data
    import split as split_mod
    X, y = data.load_clean()
    sp = split_mod.load_split(X, y)
    preds = fe.load_preds(sp["y_val"], sp["y_test"])  # levanta ValueError se desalinhado
    assert len(preds[("gbm", "test")]) == len(sp["y_test"])
