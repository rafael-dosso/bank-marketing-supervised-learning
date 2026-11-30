import numpy as np
import pandas as pd

import vazamento as v


def test_table_format_and_plot(tmp_path):
    rng = np.random.RandomState(0)
    rows = []
    for m in ("logistic", "gbm"):
        for flag in (False, True):
            y = rng.randint(0, 2, 200)
            p = rng.rand(200)
            rows.append({"modelo": m, "com_duration": flag, **v.metrics(y, p)})
    df = v.build_table(rows)
    assert list(df.columns) == v.COLS
    sem = df[~df.com_duration]
    assert np.allclose(sem[["delta_pr_auc", "delta_roc_auc", "delta_brier"]], 0)
    com = df[df.com_duration].iloc[0]
    base = df[(df.modelo == com.modelo) & ~df.com_duration].iloc[0]
    assert np.isclose(com.delta_roc_auc, com.roc_auc - base.roc_auc)
    out = tmp_path / "v.png"
    v.plot(df, out)
    assert out.exists()
    df.to_csv(tmp_path / "v.csv", index=False)
    assert pd.read_csv(tmp_path / "v.csv").shape == (4, len(v.COLS))


def test_make_model_synthetic_fit():
    rng = np.random.RandomState(0)
    n = 300
    X = pd.DataFrame({c: rng.randn(n) for c in ["age", "balance", "day", "campaign", "pdays",
                                                 "previous", "prev_contacted", "duration"]})
    for c in v.config.CATEGORICAL:
        X[c] = rng.choice(["a", "b"], n)
    y = (X.duration + rng.randn(n) > 0).astype(int)
    for name, params in [("logistic", {"C": 0.1, "penalty": "l1"}),
                         ("gbm", {"n_estimators": 10, "num_leaves": 7})]:
        p = v.make_model(name, True, params).fit(X, y).predict_proba(X)[:, 1]
        assert v.metrics(y, p)["roc_auc"] > 0.8
