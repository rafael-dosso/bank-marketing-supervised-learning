"""Métricas e contrato de saída entre Pessoa A e Pessoa B.

REGRA: todo modelo salva as probabilidades de `val` e `test` via `save_predictions`.
A Etapa 2 (calibração, limiar de Bayes, bootstrap) usa só esses arquivos, sem retreinar.
"""
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             log_loss, precision_score, recall_score, roc_auc_score)

import config


def compute_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "pr_auc": average_precision_score(y_true, proba),  # métrica principal
        "roc_auc": roc_auc_score(y_true, proba),
        "brier": brier_score_loss(y_true, proba),
        "log_loss": log_loss(y_true, proba, labels=[0, 1]),
        "f1": f1_score(y_true, pred, zero_division=0),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
    }


def save_predictions(model_name: str, split_name: str, index, proba) -> None:
    """Grava results/preds/{model}_{split}.csv com colunas `index` e `proba`."""
    config.PREDS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"index": list(index), "proba": proba}).to_csv(
        config.PREDS_DIR / f"{model_name}_{split_name}.csv", index=False)


def load_predictions(model_name: str, split_name: str) -> pd.Series:
    df = pd.read_csv(config.PREDS_DIR / f"{model_name}_{split_name}.csv")
    return pd.Series(df["proba"].values, index=df["index"].values, name=model_name)


def save_model_outputs(name: str, model, split: dict) -> None:
    """Atalho: salva probabilidades de val e test de um Pipeline já ajustado."""
    for s in ("val", "test"):
        save_predictions(name, s, split[f"X_{s}"].index,
                         model.predict_proba(split[f"X_{s}"])[:, 1])


def summary_table(split: dict, split_name: str = "val") -> pd.DataFrame:
    """Lê todas as predições salvas de `split_name` e gera results/metrics_{split_name}.csv."""
    y = split[f"y_{split_name}"]
    rows = {}
    for f in sorted(config.PREDS_DIR.glob(f"*_{split_name}.csv")):
        name = f.stem[: -len(split_name) - 1]
        p = load_predictions(name, split_name).loc[y.index]
        rows[name] = compute_metrics(y, p.values)
    table = pd.DataFrame(rows).T.sort_values("pr_auc", ascending=False)
    table.to_csv(config.RESULTS_DIR / f"metrics_{split_name}.csv")
    return table
