import pytest

import main as m


@pytest.fixture
def calls(monkeypatch):
    log = []
    monkeypatch.setattr(m.data, "download_raw", lambda: log.append("download"))
    monkeypatch.setattr(m.data, "load_clean", lambda: ("X", "y"))
    monkeypatch.setattr(m.data, "sanity_report", lambda X, y: "ok")
    monkeypatch.setattr(m.gate, "run_gate", lambda X, y: log.append("gate"))
    sp = {k: [] for k in ("X_train", "X_val", "X_test")}
    monkeypatch.setattr(m.split_mod, "load_split", lambda X, y: (log.append("split"), sp)[1])
    monkeypatch.setattr(m.models_base, "run", lambda s: log.append("base"))
    monkeypatch.setattr(m.models_ensemble, "run", lambda s: log.append("ensemble"))
    monkeypatch.setattr(m.final_eval, "main", lambda: log.append("final"))
    monkeypatch.setattr(m.interpret, "main", lambda: log.append("interp"))
    monkeypatch.setattr(m.robustez, "main", lambda: log.append("robustez"))
    monkeypatch.setattr(m.vazamento, "main", lambda: log.append("vazamento"))

    class T:
        def to_string(self):
            return ""

        def round(self, n):
            return self

    monkeypatch.setattr(m.evaluate, "summary_table", lambda s, w: T())
    monkeypatch.setattr(m, "check_prerequisites", lambda stage: log.append(f"check_{stage}"))
    return log


def test_parser():
    ap = m.build_parser()
    a = ap.parse_args([])
    assert a.only is None and not a.skip_gate
    a = ap.parse_args(["--only", "interp", "--skip-gate"])
    assert a.only == "interp" and a.skip_gate
    with pytest.raises(SystemExit):
        ap.parse_args(["--only", "xyz"])


def test_full_order(calls):
    m.main([])
    assert calls == ["download", "gate", "split", "base", "ensemble", "final", "interp", "robustez", "vazamento"]


def test_skip_gate(calls):
    m.main(["--skip-gate"])
    assert "gate" not in calls and calls[-4:] == ["final", "interp", "robustez", "vazamento"]


@pytest.mark.parametrize("stage", m.STAGES)
def test_only(calls, stage):
    m.main(["--only", stage, "--skip-gate"])
    ran = [c for c in calls if c in m.STAGES]
    assert ran == [stage]
    assert ("check_" + stage in calls) == (stage in m.NEEDS_TRAINING)


def test_missing_prereqs_message(monkeypatch, tmp_path):
    monkeypatch.setattr(m.config, "PREDS_DIR", tmp_path)
    monkeypatch.setattr(m.config, "RESULTS_DIR", tmp_path)
    with pytest.raises(SystemExit) as e:
        m.check_prerequisites("final")
    assert "--only base" in str(e.value) and "ensemble" in str(e.value)
