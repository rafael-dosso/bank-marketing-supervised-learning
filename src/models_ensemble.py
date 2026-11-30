"""PESSOA B — ensembles: Random Forest (bagging) e Gradient Boosting (LightGBM).

Mesmo contrato de models_base: `run(split)` salva probabilidades de val/test via
`save_model_outputs` e retorna {nome: Pipeline}.

Protocolo: hiperparâmetros escolhidos por CV estratificado de 5 partes SOMENTE no treino
(scoring = PR-AUC). A validação só serve para reportar e para a decomposição viés-variância;
o teste nunca é tocado aqui (só `save_model_outputs` o usa).
Todas as análises de sensibilidade são feitas por CV no TREINO (média das 5 partes).
"""
import json
import time

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,  # noqa: E402
                                     train_test_split)
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

import config  # noqa: E402
from evaluate import save_model_outputs  # noqa: E402
from preprocess import make_preprocessor  # noqa: E402

N_JOBS = 4
FIG_DIR = config.RESULTS_DIR / "figures"
BEST: dict = {}  # preenchido por fit_random_forest / fit_gbm


def _cv(n_splits: int = 5) -> StratifiedKFold:
    return StratifiedKFold(n_splits, shuffle=True, random_state=config.SEED)


def _fold_data(split: dict, kind: str, n_splits: int = 5):
    """Para cada parte da CV (só no treino): pré-processador ajustado SÓ no treino da parte."""
    X, y = split["X_train"], split["y_train"]
    folds = []
    for tr, va in _cv(n_splits).split(X, y):
        pre = make_preprocessor(kind)
        Xt = pre.fit_transform(X.iloc[tr])
        Xv = pre.transform(X.iloc[va])
        folds.append((Xt, y.iloc[tr].values, Xv, y.iloc[va].values))
    return folds


# ----------------------------------------------------------------------------- RF
RF_GRID = {"clf__n_estimators": [100, 300, 600], "clf__max_depth": [None, 10, 20],
           "clf__max_features": ["sqrt", 0.3], "clf__min_samples_leaf": [1, 5, 20]}


def fit_random_forest(split: dict, n_iter: int = 12, cv: int = 5, grid: dict | None = None):
    pipe = Pipeline([("pre", make_preprocessor("tree")),
                     ("clf", RandomForestClassifier(n_jobs=N_JOBS, random_state=config.SEED))])
    search = RandomizedSearchCV(pipe, grid or RF_GRID, n_iter=n_iter, cv=_cv(cv),
                                scoring="average_precision", random_state=config.SEED,
                                n_jobs=1, refit=True)
    search.fit(split["X_train"], split["y_train"])
    BEST["random_forest"] = {
        "params": {k.replace("clf__", ""): v for k, v in search.best_params_.items()},
        "cv_pr_auc": float(search.best_score_)}
    return search.best_estimator_


# ---------------------------------------------------------------------------- GBM
GBM_SPACE = {"learning_rate": [0.01, 0.05, 0.1], "num_leaves": [7, 15, 31, 63],
             "min_child_samples": [10, 20, 50, 100], "subsample": [0.6, 0.8, 1.0],
             "colsample_bytree": [0.5, 0.8, 1.0]}
MAX_TREES = 3000


def _gbm_params(**kw) -> dict:
    p = dict(n_jobs=N_JOBS, random_state=config.SEED, verbose=-1, deterministic=True,
             force_row_wise=True, subsample_freq=1, reg_lambda=1.0)
    p.update(kw)
    return p


def _gbm_cv(params: dict, folds, max_trees: int = MAX_TREES):
    """CV com early stopping interno: em cada parte, 15% do TREINO DA PARTE é separado para
    parada antecipada; a parte de validação da CV só mede o PR-AUC. Retorna (média, best_iters)."""
    scores, iters = [], []
    for Xt, yt, Xv, yv in folds:
        Xa, Xb, ya, yb = train_test_split(Xt, yt, test_size=0.15, stratify=yt,
                                          random_state=config.SEED)
        m = lgb.LGBMClassifier(n_estimators=max_trees, **_gbm_params(**params))
        m.fit(Xa, ya, eval_set=[(Xb, yb)], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)])
        iters.append(max(int(m.best_iteration_ or max_trees), 1))
        scores.append(average_precision_score(yv, m.predict_proba(Xv)[:, 1]))
    return float(np.mean(scores)), iters


def fit_gbm(split: dict, n_iter: int = 16, cv: int = 5, space: dict | None = None,
            max_trees: int = MAX_TREES):
    folds = _fold_data(split, "ordinal", cv)
    rng = np.random.RandomState(config.SEED)
    space = space or GBM_SPACE
    best = None
    for _ in range(n_iter):
        params = {k: v[rng.randint(len(v))] for k, v in space.items()}
        score, iters = _gbm_cv(params, folds, max_trees)
        if best is None or score > best[0]:
            best = (score, params, iters)
    score, params, iters = best
    n_est = int(round(np.median(iters) * 1.1))  # +10%: o treino final tem ~25% mais dados
    BEST["gbm"] = {"params": {**params, "n_estimators": n_est}, "cv_pr_auc": score,
                   "best_iter_per_fold": iters}
    clf = lgb.LGBMClassifier(n_estimators=n_est, **_gbm_params(**params))
    return Pipeline([("pre", make_preprocessor("ordinal")), ("clf", clf)]).fit(
        split["X_train"], split["y_train"])


# ------------------------------------------------------------------- sensibilidade
def _plot(xs, ys, xlabel, title, fname, logx=False, labels=None):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, y in ys.items():
        ax.plot(xs if labels is None else range(len(xs)), y, marker="o", label=name)
    if labels is not None:
        ax.set_xticks(range(len(xs)), labels)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("PR-AUC (CV no treino)")
    ax.set_title(title)
    ax.grid(alpha=.3)
    if len(ys) > 1:
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / fname, dpi=150)
    plt.close(fig)


def sensitivity(split: dict, n_splits: int = 5) -> pd.DataFrame:
    """Curvas de PR-AUC (CV 5 partes no treino) vs M, profundidade e η. Salva figuras."""
    rows = []
    rf_p = dict(BEST["random_forest"]["params"])
    gb_p = dict(BEST["gbm"]["params"])
    gb_n = gb_p.pop("n_estimators")

    # RF vs M: uma floresta grande; curva acumulada sobre as primeiras m árvores
    folds_t = _fold_data(split, "tree", n_splits)
    ms = [1, 5, 10, 25, 50, 100, 200, 300, 450, 600]
    curve = np.zeros(len(ms))
    for Xt, yt, Xv, yv in folds_t:
        rf = RandomForestClassifier(**{**rf_p, "n_estimators": ms[-1]}, n_jobs=N_JOBS,
                                    random_state=config.SEED).fit(Xt, yt)
        cum = np.cumsum([t.predict_proba(Xv)[:, 1] for t in rf.estimators_], axis=0)
        curve += [average_precision_score(yv, cum[m - 1] / m) for m in ms]
    curve /= n_splits
    rows += [("rf", "M", m, s) for m, s in zip(ms, curve)]
    _plot(ms, {"Random Forest": curve}, "Número de árvores (M)",
          "RF: PR-AUC vs número de árvores", "ens_rf_vs_M.png")

    # RF vs profundidade
    depths = [2, 4, 6, 8, 12, 16, 24, None]
    rf_d = []
    for d in depths:
        s = []
        for Xt, yt, Xv, yv in folds_t:
            rf = RandomForestClassifier(**{**rf_p, "max_depth": d}, n_jobs=N_JOBS,
                                        random_state=config.SEED).fit(Xt, yt)
            s.append(average_precision_score(yv, rf.predict_proba(Xv)[:, 1]))
        rf_d.append(np.mean(s))
        rows.append(("rf", "max_depth", -1 if d is None else d, rf_d[-1]))
    _plot(depths, {"Random Forest": rf_d}, "Profundidade máxima (None = ilimitada)",
          "RF: PR-AUC vs profundidade", "ens_rf_vs_depth.png",
          labels=[str(d) if d else "None" for d in depths])

    # GBM vs M: modelo com η e estrutura ótimos, sem parada antecipada, avaliando prefixos
    folds_o = _fold_data(split, "ordinal", n_splits)
    ms_g = sorted({int(x) for x in np.linspace(1, 2 * gb_n, 14)} | {gb_n})
    curve = np.zeros(len(ms_g))
    for Xt, yt, Xv, yv in folds_o:
        m = lgb.LGBMClassifier(n_estimators=ms_g[-1], **_gbm_params(**gb_p)).fit(Xt, yt)
        curve += [average_precision_score(yv, m.predict_proba(Xv, num_iteration=k)[:, 1])
                  for k in ms_g]
    curve /= n_splits
    rows += [("gbm", "M", k, s) for k, s in zip(ms_g, curve)]
    _plot(ms_g, {"GBM": curve}, "Número de árvores (M)",
          "GBM: PR-AUC vs número de árvores", "ens_gbm_vs_M.png")

    # GBM vs profundidade (num_leaves) e vs η, com M ajustado por parada antecipada
    leaves = [3, 7, 15, 31, 63, 127]
    sc = []
    for nl in leaves:
        s, it = _gbm_cv({**gb_p, "num_leaves": nl}, folds_o)
        sc.append(s)
        rows.append(("gbm", "num_leaves", nl, s))
    _plot(leaves, {"GBM": sc}, "Número de folhas por árvore (num_leaves)",
          "GBM: PR-AUC vs complexidade da árvore (M por parada antecipada)",
          "ens_gbm_vs_depth.png")
    etas = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3]
    sc, its = [], []
    for eta in etas:
        s, it = _gbm_cv({**gb_p, "learning_rate": eta}, folds_o)
        sc.append(s)
        its.append(float(np.median(it)))
        rows.append(("gbm", "learning_rate", eta, s))
        rows.append(("gbm", "best_M_at_learning_rate", eta, its[-1]))
    _plot(etas, {"GBM": sc}, "Taxa de aprendizado η (M por parada antecipada)",
          "GBM: PR-AUC vs taxa de aprendizado", "ens_gbm_vs_eta.png", logx=True)
    return pd.DataFrame(rows, columns=["modelo", "eixo", "valor", "pr_auc_cv"])


# --------------------------------------------------------------- viés-variância
def _reference_models(split: dict) -> dict:
    """Modelos (não ajustados) para a decomposição; CART e logística são referências locais."""
    rf = clone(BEST_PIPES["random_forest"])
    gbm = clone(BEST_PIPES["gbm"])
    cart = Pipeline([("pre", make_preprocessor("tree")),
                     ("clf", DecisionTreeClassifier(max_depth=None, random_state=config.SEED))])
    lr = Pipeline([("pre", make_preprocessor("linear")),
                   ("clf", LogisticRegression(C=1.0, max_iter=2000, random_state=config.SEED))])
    return {"cart": cart, "logistica": lr, "random_forest": rf, "gbm": gbm}


BEST_PIPES: dict = {}


def bias_variance(split: dict, n_boot: int = 25) -> pd.DataFrame:
    """Decomposição do erro quadrático (Brier) no val, sobre n_boot reamostras bootstrap do treino.
    Por exemplo: p̄ = média das previsões; variância = var entre reamostras; bias² = (p̄ - y)².
    Atenção: com rótulo 0/1 o 'viés²' inclui o ruído irredutível (comum a todos os modelos);
    brier_total = bias2 + variance (identidade exata)."""
    X, y = split["X_train"], split["y_train"]
    Xv, yv = split["X_val"], split["y_val"].values
    rng = np.random.RandomState(config.SEED)
    boots = [rng.randint(0, len(X), len(X)) for _ in range(n_boot)]
    rows = []
    for name, model in _reference_models(split).items():
        P = np.empty((n_boot, len(Xv)))
        for b, ix in enumerate(boots):
            m = clone(model).fit(X.iloc[ix], y.iloc[ix])
            P[b] = m.predict_proba(Xv)[:, 1]
        mean = P.mean(0)
        rows.append({"modelo": name, "bias2": float(np.mean((mean - yv) ** 2)),
                     "variance": float(P.var(0).mean()),
                     "brier_total": float(np.mean((P - yv) ** 2)), "n_bootstrap": n_boot})
    df = pd.DataFrame(rows)
    df.to_csv(config.RESULTS_DIR / "bias_variance.csv", index=False)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(df["modelo"], df["bias2"], label="viés² (inclui ruído)")
    ax.bar(df["modelo"], df["variance"], bottom=df["bias2"], label="variância")
    ax.set_ylabel("Erro quadrático (Brier) no val")
    ax.set_ylim(df["brier_total"].min() * 0.8, df["brier_total"].max() * 1.05)
    ax.set_title("Decomposição viés-variância (bootstrap do treino)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ens_bias_variance.png", dpi=150)
    plt.close(fig)
    return df


BUILDERS = {"random_forest": fit_random_forest, "gbm": fit_gbm}


def run(split: dict) -> dict:
    models = {}
    for name, builder in BUILDERS.items():
        t0 = time.time()
        try:
            model = builder(split)
        except NotImplementedError:
            print(f"[models_ensemble] {name}: TODO (pulado)")
            continue
        save_model_outputs(name, model, split)
        models[name] = model
        BEST_PIPES[name] = model
        print(f"[models_ensemble] {name}: ok ({time.time() - t0:.0f}s) "
              f"cv_pr_auc={BEST[name]['cv_pr_auc']:.4f}")
    if len(models) == 2:
        config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        (config.RESULTS_DIR / "best_params_ensemble.json").write_text(
            json.dumps(BEST, indent=2, default=str))
        t0 = time.time()
        sensitivity(split)
        print(f"[models_ensemble] sensibilidade: ok ({time.time() - t0:.0f}s)")
        t0 = time.time()
        print(bias_variance(split).round(5).to_string(index=False))
        print(f"[models_ensemble] viés-variância: ok ({time.time() - t0:.0f}s)")
    return models
