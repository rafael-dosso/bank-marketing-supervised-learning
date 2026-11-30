"""Etapa 3 — robustez a outras divisões treino/validação/teste.

Para cada semente de divisão (≠ 42) gera em memória uma divisão estratificada 60/20/20
(mesma lógica de `split.make_split`, mas com a semente como parâmetro e SEM gravar
`data/splits.json`), treina GBM, RF e logística com os hiperparâmetros JÁ ESCOLHIDOS
(sem nova busca) usando só o treino e avalia no teste daquela divisão.
Saídas: results/robustez.csv e results/figures/robustez.png.
"""
import json
import time

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

import config  # noqa: E402
import data  # noqa: E402
from evaluate import compute_metrics  # noqa: E402
from preprocess import make_preprocessor  # noqa: E402

N_JOBS = 4
SEEDS = [1, 2, 3, 4, 5]
MODELS = ["gbm", "random_forest", "logistica"]
OUT_CSV = config.RESULTS_DIR / "robustez.csv"
OUT_FIG = config.RESULTS_DIR / "figures" / "robustez.png"


def make_split_seed(X: pd.DataFrame, y: pd.Series, seed: int) -> dict:
    """Mesma lógica de split.make_split (60/20/20 estratificada), com semente variável, em memória."""
    idx = np.arange(len(y))
    rest, test = train_test_split(idx, test_size=config.TEST_SIZE, stratify=y, random_state=seed)
    val_frac = config.VAL_SIZE / (1 - config.TEST_SIZE)
    train, val = train_test_split(rest, test_size=val_frac, stratify=y.iloc[rest],
                                  random_state=seed)
    out = {}
    for name, ix in (("train", train), ("val", val), ("test", test)):
        ix = np.sort(ix)
        out[f"X_{name}"], out[f"y_{name}"] = X.iloc[ix], y.iloc[ix]
    return out


def load_params() -> dict:
    ens = json.loads((config.RESULTS_DIR / "best_params_ensemble.json").read_text())
    base = json.loads((config.RESULTS_DIR / "best_params_base.json").read_text())
    return {"gbm": ens["gbm"]["params"], "random_forest": ens["random_forest"]["params"],
            "logistica": base["logistic"]["best_params"]}


def build_models(params: dict) -> dict:
    """Pipelines com os hiperparâmetros fixos (mesmos construtores de models_ensemble/base)."""
    gbm_p = dict(params["gbm"])
    gbm = lgb.LGBMClassifier(**gbm_p, n_jobs=N_JOBS, random_state=config.SEED, verbose=-1,
                             deterministic=True, force_row_wise=True, subsample_freq=1,
                             reg_lambda=1.0)
    rf = RandomForestClassifier(**params["random_forest"], n_jobs=N_JOBS,
                                random_state=config.SEED)
    lp = {k.replace("model__", ""): v for k, v in params["logistica"].items()}
    lr = LogisticRegression(solver="saga", max_iter=2000, random_state=config.SEED, **lp)
    return {"gbm": Pipeline([("pre", make_preprocessor("ordinal")), ("clf", gbm)]),
            "random_forest": Pipeline([("pre", make_preprocessor("tree")), ("clf", rf)]),
            "logistica": Pipeline([("pre", make_preprocessor("linear")), ("model", lr)])}


def evaluate_seed(split: dict, params: dict) -> list[dict]:
    rows = []
    for name, pipe in build_models(params).items():
        pipe.fit(split["X_train"], split["y_train"])
        m = compute_metrics(split["y_test"], pipe.predict_proba(split["X_test"])[:, 1])
        rows.append({"modelo": name, **{k: m[k] for k in ("pr_auc", "roc_auc", "brier")}})
    return rows


def build_table(per_seed: dict) -> pd.DataFrame:
    """per_seed: {seed: [linhas por modelo]} -> tabela longa + Δ por semente + resumo."""
    rows = []
    for seed, lst in per_seed.items():
        pr = {r["modelo"]: r["pr_auc"] for r in lst}
        for r in lst:
            rows.append({"seed": seed, **r, "delta_gbm_logistica": np.nan, "delta_gbm_rf": np.nan})
        rows.append({"seed": seed, "modelo": "delta", "pr_auc": np.nan, "roc_auc": np.nan,
                     "brier": np.nan, "delta_gbm_logistica": pr["gbm"] - pr["logistica"],
                     "delta_gbm_rf": pr["gbm"] - pr["random_forest"]})
    df = pd.DataFrame(rows)
    cols = ["pr_auc", "roc_auc", "brier", "delta_gbm_logistica", "delta_gbm_rf"]
    for stat, fn in (("media", lambda s: s.mean()), ("desvio", lambda s: s.std(ddof=1)),
                     ("min", lambda s: s.min()), ("max", lambda s: s.max())):
        for modelo in MODELS + ["delta"]:
            sub = df[df["modelo"] == modelo]
            row = {"seed": stat, "modelo": modelo}
            row.update({c: (fn(sub[c].dropna()) if sub[c].notna().any() else np.nan)
                        for c in cols})
            rows.append(row)
    return pd.DataFrame(rows)[["seed", "modelo"] + cols]


def plot(df: pd.DataFrame, path=OUT_FIG) -> None:
    sub = df[df["modelo"].isin(MODELS) & df["seed"].map(lambda s: str(s).lstrip("-").isdigit())]
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for i, m in enumerate(MODELS):
        d = sub[sub["modelo"] == m]["pr_auc"].astype(float)
        x = np.full(len(d), i) + np.linspace(-0.12, 0.12, len(d))
        ax.scatter(x, d, alpha=.7, label=f"{m} (por semente)")
        ax.errorbar(i + 0.3, d.mean(), yerr=d.std(ddof=1), fmt="D", color="k", capsize=4,
                    label="média ± desvio" if i == 0 else None)
    ax.set_xticks(range(len(MODELS)), MODELS)
    ax.set_ylabel("PR-AUC no teste")
    ax.set_title("Robustez a outras divisões treino/val/teste")
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(seeds=SEEDS, X=None, y=None, params=None) -> pd.DataFrame:
    if X is None:
        X, y = data.load_clean()
    params = params or load_params()
    per_seed = {}
    for s in seeds:
        t0 = time.time()
        per_seed[s] = evaluate_seed(make_split_seed(X, y, s), params)
        print(f"[robustez] seed {s}: {time.time() - t0:.0f}s "
              + " ".join(f"{r['modelo']}={r['pr_auc']:.4f}" for r in per_seed[s]), flush=True)
    return build_table(per_seed)


def main() -> None:
    t0 = time.time()
    df = run()
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    plot(df)
    print(df.round(4).to_string(index=False))
    print(f"[robustez] tempo total: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
