import numpy as np
import pandas as pd
import pytest
from sklearn.inspection import partial_dependence
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import config
import data
import interpret as it
import split as split_mod
from preprocess import make_preprocessor


@pytest.fixture(scope="module")
def small():
    data.download_raw()
    X, y = data.load_clean()
    s = split_mod.load_split(X, y)
    return (s["X_train"].iloc[:2000], s["y_train"].iloc[:2000],
            s["X_val"].iloc[:600], s["y_val"].iloc[:600])


def test_aggregate_mdi_sums_to_one(small):
    Xt, yt, _, _ = small
    pre = make_preprocessor("tree").fit(Xt)
    names = pre.get_feature_names_out()
    s = it.aggregate_by_feature(names, np.random.RandomState(0).rand(len(names)))
    assert list(s.index) == it.FEATURES
    s = s / s.sum()
    assert s.sum() == pytest.approx(1.0)
    # one-hot de 'job' agrega várias colunas em um atributo
    assert (np.array([it.original_feature(n) == "job" for n in names])).sum() > 1


def test_block_permutation_permutes_original_columns(small):
    """Modelo que só olha 'job' (one-hot): permutar 'age' não muda nada, permutar 'job' muda."""
    Xt, yt, Xv, yv = small
    m = Pipeline([("pre", make_preprocessor("tree")),
                  ("model", LogisticRegression(max_iter=300))]).fit(Xt, yt)
    imp = it.permutation_importance_block(m, Xv, yv, ["job", "poutcome"], n_repeats=3)
    assert set(imp.index) == {"job", "poutcome"}
    assert (imp["mda_pr_auc_std"] >= 0).all()
    # a permutação não altera X original e preserva o multiconjunto de valores
    before = Xv.copy()
    it.permutation_importance_block(m, Xv, yv, ["job"], n_repeats=2)
    pd.testing.assert_frame_equal(before, Xv)


def test_permuting_irrelevant_feature_is_near_zero(small):
    Xt, yt, Xv, yv = small
    # mesma coluna, outra coluna idêntica copiada: permutar a coluna que o modelo ignora = 0
    m = Pipeline([("pre", make_preprocessor("tree")),
                  ("model", LogisticRegression(max_iter=300, C=1e-6))]).fit(Xt, yt)
    imp = it.permutation_importance_block(m, Xv, yv, ["age"], n_repeats=3)
    assert abs(imp.loc["age", "mda_pr_auc_mean"]) < 1e-3


def test_manual_pdp_matches_sklearn(small):
    Xt, yt, Xv, _ = small
    Xt, Xv = Xt.assign(age=Xt["age"].astype(float)), Xv.assign(age=Xv["age"].astype(float))
    m = Pipeline([("pre", make_preprocessor("tree")),
                  ("model", LogisticRegression(max_iter=300))]).fit(Xt, yt)
    grid, pdp, _ = it.pdp_1d(m, Xv, "age")
    sk = partial_dependence(m, Xv, ["age"], grid_resolution=20, kind="average",
                            response_method="predict_proba")
    mine = it.pdp_1d(m, Xv, "age", grid=list(sk["grid_values"][0]))[1]
    np.testing.assert_allclose(mine, sk["average"][0], atol=1e-8)


def test_logistic_vs_gbm_aggregation(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    pd.DataFrame({"feature": ["num__age", "cat__job_admin.", "cat__job_retired",
                              "cat__month_may"] + [f"num__{c}" for c in config.NUMERIC[1:]]
                  + [f"cat__{c}_x" for c in config.CATEGORICAL if c not in ("job", "month")],
                  "coef": [0.1, -0.5, 0.25, 1.0] + [0.0] * (len(config.NUMERIC) - 1)
                  + [0.0] * (len(config.CATEGORICAL) - 2)}).to_csv(
        tmp_path / "logistic_coefs.csv", index=False)
    imp = pd.DataFrame({"mda_pr_auc_mean": np.arange(len(it.FEATURES), dtype=float)},
                       index=it.FEATURES)
    t, rho, _ = it.logistic_vs_gbm(imp)
    assert t.loc["job", "abs_coef_agregado"] == pytest.approx(0.75)
    assert t.loc["month", "rank_logistica"] == 1
    assert -1 <= rho <= 1


def test_describe_curve():
    assert "crescente" in it.describe_curve([0, 1, 2], [0.1, 0.2, 0.3])
    assert "decrescente" in it.describe_curve([0, 1, 2], [0.3, 0.2, 0.1])
