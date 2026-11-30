import numpy as np
import pytest

import data
import evaluate
import models_ensemble as me
import split as split_mod


@pytest.fixture(scope="module")
def small():
    data.download_raw()
    X, y = data.load_clean()
    s = split_mod.load_split(X, y)
    return {"X_train": s["X_train"].iloc[:2500], "y_train": s["y_train"].iloc[:2500],
            "X_val": s["X_val"].iloc[:800], "y_val": s["y_val"].iloc[:800],
            "X_test": s["X_test"].iloc[:800], "y_test": s["y_test"].iloc[:800]}


def test_rf_and_gbm_outputs(small, tmp_path, monkeypatch):
    monkeypatch.setattr("config.PREDS_DIR", tmp_path)
    rf = me.fit_random_forest(small, n_iter=1, cv=2,
                              grid={"clf__n_estimators": [20], "clf__max_depth": [5]})
    gbm = me.fit_gbm(small, n_iter=1, cv=2, max_trees=40,
                     space={"learning_rate": [0.1], "num_leaves": [7]})
    for name, m in (("random_forest", rf), ("gbm", gbm)):
        p = m.predict_proba(small["X_val"])[:, 1]
        assert p.shape == (800,) and np.all((p >= 0) & (p <= 1))
        evaluate.save_model_outputs(name, m, small)
        for sp in ("val", "test"):
            saved = evaluate.load_predictions(name, sp)
            assert list(saved.index) == list(small[f"X_{sp}"].index)
    assert me.BEST["gbm"]["params"]["n_estimators"] >= 1
