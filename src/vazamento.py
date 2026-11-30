"""Quantifica o vazamento de `duration`: modelos com e sem o atributo, avaliados na VALIDAÇÃO.

Treino apenas no conjunto de treino (partições de data/splits.json); teste nunca é tocado.
Saídas: results/vazamento.csv e results/figures/vazamento.png.
Uso: uv run python src/vazamento.py
"""
import json
import time

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler  # noqa: E402

import config  # noqa: E402
from data import load_clean  # noqa: E402
from split import load_split  # noqa: E402

N_JOBS = 4
OUT_CSV = config.RESULTS_DIR / "vazamento.csv"
OUT_PNG = config.RESULTS_DIR / "figures" / "vazamento.png"
COLS = ["modelo", "com_duration", "pr_auc", "roc_auc", "brier",
        "delta_pr_auc", "delta_roc_auc", "delta_brier"]


def load_with_duration() -> tuple[pd.DataFrame, pd.Series]:
    """X do projeto (mesma limpeza) + `duration` como atributo numérico extra (mesmas linhas)."""
    X, y = load_clean()
    raw = pd.read_csv(config.RAW_CSV, sep=";", usecols=["duration"])
    X = X.copy()
    X["duration"] = raw["duration"].to_numpy()
    return X, y


def make_pre(kind: str, with_duration: bool) -> ColumnTransformer:
    """Mesmo pré-processamento de preprocess.make_preprocessor, com `duration` opcional."""
    numeric = config.NUMERIC + (["duration"] if with_duration else [])
    steps = [("imp", SimpleImputer(strategy="median"))]
    if kind == "linear":
        steps.append(("sc", StandardScaler()))
        cat = OneHotEncoder(handle_unknown="ignore")
    else:
        cat = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    return ColumnTransformer([("num", Pipeline(steps), numeric),
                              ("cat", cat, config.CATEGORICAL)])


def make_model(name: str, with_duration: bool, params: dict) -> Pipeline:
    if name == "logistic":
        clf = LogisticRegression(solver="saga", max_iter=2000, random_state=config.SEED,
                                 **params)
        return Pipeline([("pre", make_pre("linear", with_duration)), ("model", clf)])
    clf = lgb.LGBMClassifier(n_jobs=N_JOBS, random_state=config.SEED, verbose=-1,
                             deterministic=True, force_row_wise=True, subsample_freq=1,
                             reg_lambda=1.0, **params)
    return Pipeline([("pre", make_pre("ordinal", with_duration)), ("clf", clf)])


def metrics(y, p) -> dict:
    return {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
            "brier": brier_score_loss(y, p)}


def build_table(rows: list[dict]) -> pd.DataFrame:
    """rows: dicts com modelo, com_duration (bool), pr_auc, roc_auc, brier.
    Acrescenta deltas vs a versão SEM duration do mesmo modelo."""
    df = pd.DataFrame(rows)
    out = []
    for _, r in df.iterrows():
        base = df[(df.modelo == r.modelo) & (~df.com_duration.astype(bool))].iloc[0]
        d = {f"delta_{k}": r[k] - base[k] for k in ("pr_auc", "roc_auc", "brier")}
        out.append({**r.to_dict(), **d})
    return pd.DataFrame(out)[COLS]


def plot(df: pd.DataFrame, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    models = [m for m in df.modelo.unique() if m != "duration_sozinho"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, metric, title in zip(axes, ["pr_auc", "roc_auc"], ["PR-AUC", "ROC-AUC"]):
        x = np.arange(len(models))
        for off, flag, label in [(-0.2, False, "sem duration"), (0.2, True, "com duration")]:
            v = [df[(df.modelo == m) & (df.com_duration == flag)][metric].iloc[0] for m in models]
            bars = ax.bar(x + off, v, 0.4, label=label)
            ax.bar_label(bars, fmt="%.3f", fontsize=8)
        ax.set_xticks(x, models)
        ax.set_title(f"{title} na validação")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    X, y = load_with_duration()
    s = load_split(X, y)
    base = json.loads((config.RESULTS_DIR / "best_params_base.json").read_text())
    ens = json.loads((config.RESULTS_DIR / "best_params_ensemble.json").read_text())
    params = {
        "logistic": {k.replace("model__", ""): v
                     for k, v in base["logistic"]["best_params"].items()},
        "gbm": ens["gbm"]["params"],
    }
    rows = []
    for name in ("logistic", "gbm"):
        for flag in (False, True):
            pipe = make_model(name, flag, params[name]).fit(s["X_train"], s["y_train"])
            p = pipe.predict_proba(s["X_val"])[:, 1]
            rows.append({"modelo": name, "com_duration": flag, **metrics(s["y_val"], p)})
            print(name, flag, {k: round(v, 4) for k, v in rows[-1].items()
                               if isinstance(v, float)}, flush=True)
    df = build_table(rows)
    # Diagnóstico univariado: duration sozinho (sem ajuste de modelo) na validação.
    d, yv = s["X_val"]["duration"].to_numpy(float), s["y_val"].to_numpy()
    diag = {"modelo": "duration_sozinho", "com_duration": True,
            "pr_auc": average_precision_score(yv, d), "roc_auc": roc_auc_score(yv, d),
            "brier": np.nan, "delta_pr_auc": np.nan, "delta_roc_auc": np.nan,
            "delta_brier": np.nan}
    print("corr(duration, y) val:", round(float(np.corrcoef(d, yv)[0, 1]), 4))
    df = pd.concat([df, pd.DataFrame([diag])], ignore_index=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    plot(df, OUT_PNG)
    print(df.round(4).to_string(index=False))
    print(f"tempo: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
