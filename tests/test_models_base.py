import pytest

import data
import models_base
import split as split_mod


@pytest.fixture(scope="module")
def small():
    data.download_raw()
    X, y = data.load_clean()
    sp = split_mod.load_split(X, y)
    return {"X_train": sp["X_train"].iloc[:1500], "y_train": sp["y_train"].iloc[:1500],
            "X_val": sp["X_val"].iloc[:300], "y_val": sp["y_val"].iloc[:300]}


@pytest.mark.parametrize("fit", ["fit_logistic", "fit_cart", "fit_mlp"])
def test_fit_small(small, fit):
    model = getattr(models_base, fit)(small, quick=True, diagnostics=False)
    proba = model.predict_proba(small["X_val"])[:, 1]
    assert len(proba) == len(small["X_val"])
    assert ((proba >= 0) & (proba <= 1)).all()


def test_saved_predictions_match_split():
    import config
    import evaluate
    X, y = data.load_clean()
    sp = split_mod.load_split(X, y)
    for name in ("dummy", "logistic", "cart", "mlp"):
        if not (config.PREDS_DIR / f"{name}_val.csv").exists():
            pytest.skip("rode main.py --only base antes")
        for s in ("val", "test"):
            p = evaluate.load_predictions(name, s)
            assert list(p.index) == list(sp[f"X_{s}"].index)
            assert ((p >= 0) & (p <= 1)).all()
