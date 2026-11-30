import numpy as np
import pandas as pd
import pytest

import config
import data
import evaluate
import split as split_mod


@pytest.fixture(scope="module")
def xy():
    data.download_raw()
    return data.load_clean()


def test_no_leaky_columns(xy):
    X, _ = xy
    assert "duration" not in X.columns
    assert "y" not in X.columns
    assert set(X.columns) == set(config.NUMERIC + config.CATEGORICAL)


def test_gate_dimensions(xy):
    X, y = xy
    assert len(X) >= 1000 and X.shape[1] >= 8
    assert set(y.unique()) == {0, 1}


def test_split_disjoint_and_complete(xy):
    X, y = xy
    info = split_mod.make_split(y)
    parts = [set(info[k]) for k in ("train", "val", "test")]
    assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
    assert set().union(*parts) == set(range(len(y)))


def test_split_stratified(xy):
    _, y = xy
    info = split_mod.make_split(y)
    rates = list(info["pos_rate"].values())
    assert max(rates) - min(rates) < 0.01


def test_split_deterministic(xy, tmp_path, monkeypatch):
    _, y = xy
    monkeypatch.setattr(config, "SPLITS_JSON", tmp_path / "s.json")
    a = split_mod.make_split(y)
    (tmp_path / "s.json").unlink()
    b = split_mod.make_split(y)
    assert a == b


def test_predictions_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PREDS_DIR", tmp_path)
    idx = [5, 2, 9]
    evaluate.save_predictions("m", "val", idx, np.array([0.1, 0.5, 0.9]))
    p = evaluate.load_predictions("m", "val")
    assert list(p.index) == idx
    assert np.allclose(p.values, [0.1, 0.5, 0.9])
