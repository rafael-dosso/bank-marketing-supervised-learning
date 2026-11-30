"""Gate de sanidade do professor (projeto_apoio_gate_sanidade.ipynb) aplicado ao nosso X."""
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

import config
from preprocess import make_preprocessor

THRESHOLD = 0.92


def run_gate(X: pd.DataFrame, y: pd.Series, dataset_name: str = "Bank Marketing") -> dict:
    warnings.filterwarnings("ignore")
    pipe = Pipeline([("pre", make_preprocessor("linear")),
                     ("model", LogisticRegression(penalty="l2", C=1.0, max_iter=1000,
                                                  random_state=42))])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    res = cross_validate(pipe, X, y, cv=cv, scoring=["accuracy", "f1_weighted", "roc_auc"])
    acc, f1, auc = (float(np.mean(res[f"test_{m}"])) for m in ("accuracy", "f1_weighted", "roc_auc"))

    N, d = X.shape
    failures = []
    if N < 1000:
        failures.append(f"N = {N} < 1000")
    if d < 8:
        failures.append(f"d = {d} < 8")
    if max(acc, f1, auc) > THRESHOLD:
        failures.append(f"baseline linear > {THRESHOLD}")
    passed = not failures

    text = "\n".join([
        "=" * 72, f"RELATÓRIO DE AUDITORIA — GATE DE SANIDADE: {dataset_name}", "=" * 72,
        f"• Dimensões observadas : N = {N:,} amostras, d = {d} atributos",
        f"• Desempenho Baseline  : Acurácia = {acc:.3f} | F1 = {f1:.3f} | ROC-AUC = {auc:.3f}",
        "-" * 72,
        "✅ APROVADO NO GATE DE SANIDADE!" if passed else "❌ REPROVADO: " + "; ".join(failures),
        "=" * 72])
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "gate.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    return {"passed": passed, "N": N, "d": d, "acc": acc, "f1": f1, "auc": auc}
