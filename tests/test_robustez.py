import numpy as np
import pandas as pd

import config
import robustez as rb


def _synthetic(n=600, seed=0):
    rng = np.random.RandomState(seed)
    X = pd.DataFrame({
        "age": rng.randint(20, 70, n), "balance": rng.randn(n) * 1000,
        "day": rng.randint(1, 29, n), "campaign": rng.randint(1, 6, n),
        "pdays": -1, "previous": 0, "prev_contacted": 0,
        **{c: rng.choice(["a", "b", "c"], n) for c in config.CATEGORICAL}})
    y = pd.Series((rng.rand(n) < 0.15 + 0.1 * (X["balance"] > 500)).astype(int))
    return X, y


def test_split_seed_disjoint_stratified():
    X, y = _synthetic()
    s = rb.make_split_seed(X, y, 1)
    ix = [set(s[f"X_{k}"].index) for k in ("train", "val", "test")]
    assert not (ix[0] & ix[1] or ix[0] & ix[2] or ix[1] & ix[2])
    assert sum(map(len, ix)) == len(X)
    assert abs(len(ix[0]) / len(X) - 0.6) < 0.01
    assert abs(s["y_test"].mean() - y.mean()) < 0.01
    assert not s["X_train"].index.equals(rb.make_split_seed(X, y, 2)["X_train"].index)


def test_csv_format(tmp_path):
    X, y = _synthetic()
    params = {"gbm": {"learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 10,
                      "subsample": 0.8, "colsample_bytree": 0.8, "n_estimators": 20},
              "random_forest": {"n_estimators": 20, "min_samples_leaf": 5,
                                "max_features": 0.3, "max_depth": 5},
              "logistica": {"model__C": 0.1, "model__penalty": "l1"}}
    df = rb.run(seeds=[1, 2], X=X, y=y, params=params)
    assert list(df.columns) == ["seed", "modelo", "pr_auc", "roc_auc", "brier",
                                "delta_gbm_logistica", "delta_gbm_rf"]
    seeds = df["seed"].astype(str)
    for m in rb.MODELS:
        assert ((seeds == "1") & (df["modelo"] == m)).sum() == 1
    d = df[(seeds == "1") & (df["modelo"] == "delta")].iloc[0]
    pr = df[seeds == "1"].set_index("modelo")["pr_auc"]
    assert np.isclose(d["delta_gbm_logistica"], pr["gbm"] - pr["logistica"])
    assert np.isclose(d["delta_gbm_rf"], pr["gbm"] - pr["random_forest"])
    for stat in ("media", "desvio", "min", "max"):
        assert (seeds == stat).any()
    out = tmp_path / "f.png"
    rb.plot(df, out)
    assert out.exists()
