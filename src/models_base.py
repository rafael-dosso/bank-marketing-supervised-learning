"""PESSOA A — modelos individuais: Dummy (pronto), Logística, CART, MLP.

Contrato: `run(split)` ajusta cada modelo SÓ no treino (hiperparâmetros via CV no treino),
salva probabilidades de val/test com `save_model_outputs` e retorna {nome: Pipeline}.
Funções com NotImplementedError são puladas pelo `run`.
"""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold,
                                     learning_curve, validation_curve)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

import config
from evaluate import save_model_outputs
from preprocess import make_preprocessor

N_JOBS = 4  # nunca -1: outra sessão usa a CPU
SCORING = "average_precision"
FIG_DIR = config.RESULTS_DIR / "figures"
BEST: dict = {}  # nome -> {"best_params", "cv_pr_auc"}; gravado em best_params_base.json


def fit_dummy(split: dict) -> Pipeline:
    """Baseline ingênuo: prevê a prevalência da classe (PR-AUC ≈ taxa de positivos)."""
    pipe = Pipeline([("pre", make_preprocessor("linear")),
                     ("model", DummyClassifier(strategy="prior"))])
    return pipe.fit(split["X_train"], split["y_train"])


def _cv() -> StratifiedKFold:
    return StratifiedKFold(5, shuffle=True, random_state=config.SEED)


def _plain(params: dict) -> dict:
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}


def _record(name: str, search) -> None:
    BEST[name] = {"best_params": _plain(search.best_params_),
                  "cv_pr_auc": float(search.best_score_),
                  "cv_pr_auc_std": float(search.cv_results_["std_test_score"][search.best_index_])}


def _plot_curves(name: str, pipe: Pipeline, split: dict, param: str, values, xlabel: str,
                 title: str, log_x: bool = False, labels=None) -> None:
    """Curva de aprendizado e curva de validação (treino vs CV), só com dados de treino."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    X, y = split["X_train"], split["y_train"]
    kw = dict(cv=_cv(), scoring=SCORING, n_jobs=N_JOBS)

    sizes, tr, te = learning_curve(pipe, X, y, train_sizes=np.linspace(0.1, 1.0, 6),
                                   shuffle=True, random_state=config.SEED, **kw)
    fig, ax = plt.subplots(figsize=(6, 4))
    for m, lab, c in ((tr, "Treino", "tab:blue"), (te, "Validação cruzada", "tab:orange")):
        ax.plot(sizes, m.mean(1), "o-", label=lab, color=c)
        ax.fill_between(sizes, m.mean(1) - m.std(1), m.mean(1) + m.std(1), alpha=0.15, color=c)
    ax.set(xlabel="Tamanho do conjunto de treino", ylabel="PR-AUC (average precision)",
           title=f"Curva de aprendizado — {title}")
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(FIG_DIR / f"base_{name}_aprendizado.png", dpi=130); plt.close(fig)

    tr, te = validation_curve(pipe, X, y, param_name=param, param_range=values, **kw)
    xs = np.arange(len(values)) if labels is not None else values
    fig, ax = plt.subplots(figsize=(6, 4))
    for m, lab, c in ((tr, "Treino", "tab:blue"), (te, "Validação cruzada", "tab:orange")):
        ax.plot(xs, m.mean(1), "o-", label=lab, color=c)
        ax.fill_between(xs, m.mean(1) - m.std(1), m.mean(1) + m.std(1), alpha=0.15, color=c)
    if labels is not None:
        ax.set_xticks(xs); ax.set_xticklabels(labels)
    if log_x:
        ax.set_xscale("log")
    ax.set(xlabel=xlabel, ylabel="PR-AUC (average precision)",
           title=f"Curva de validação — {title}")
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(FIG_DIR / f"base_{name}_validacao.png", dpi=130); plt.close(fig)
    BEST.setdefault(name, {})["validation_curve"] = {
        "param": param, "values": [str(v) for v in values],
        "train_mean": tr.mean(1).tolist(), "cv_mean": te.mean(1).tolist()}


def fit_logistic(split: dict, quick: bool = False, diagnostics: bool = True) -> Pipeline:
    """Logística L1/L2 (saga). `quick`/`diagnostics=False` só para testes rápidos."""
    pipe = Pipeline([("pre", make_preprocessor("linear")),
                     ("model", LogisticRegression(solver="saga", max_iter=2000,
                                                  random_state=config.SEED))])
    Cs = np.logspace(-3, 2, 3 if quick else 11)
    grid = {"model__C": Cs, "model__penalty": ["l1", "l2"]}
    search = GridSearchCV(pipe, grid, cv=_cv(), scoring=SCORING, n_jobs=N_JOBS)
    search.fit(split["X_train"], split["y_train"])
    _record("logistic", search)
    best = search.best_estimator_
    if diagnostics:
        names = best.named_steps["pre"].get_feature_names_out()
        pd.DataFrame({"feature": names, "coef": best.named_steps["model"].coef_[0]}
                     ).to_csv(config.RESULTS_DIR / "logistic_coefs.csv", index=False)
        _plot_curves("logistic", best, split, "model__C", Cs, "C (inverso da regularização)",
                     "Regressão logística", log_x=True)
    return best


def fit_cart(split: dict, quick: bool = False, diagnostics: bool = True) -> Pipeline:
    pipe = Pipeline([("pre", make_preprocessor("tree")),
                     ("model", DecisionTreeClassifier(random_state=config.SEED))])
    grid = {"model__max_depth": [3, 8, None] if quick else [3, 5, 8, 12, None],
            "model__min_samples_leaf": [1, 20] if quick else [1, 5, 20, 50],
            "model__ccp_alpha": [0.0, 1e-4] if quick else [0.0, 1e-4, 1e-3]}
    search = GridSearchCV(pipe, grid, cv=_cv(), scoring=SCORING, n_jobs=N_JOBS)
    search.fit(split["X_train"], split["y_train"])
    _record("cart", search)
    best = search.best_estimator_
    if diagnostics:
        # profundidade sem poda nem folha mínima: expõe o overfitting (alta variância)
        base = Pipeline([("pre", make_preprocessor("tree")),
                         ("model", DecisionTreeClassifier(random_state=config.SEED))])
        depths = [1, 2, 3, 4, 6, 8, 10, 12, 15, 20, 30]
        _plot_curves("cart", base, split, "model__max_depth", depths,
                     "Profundidade máxima da árvore", "CART (sem poda)")
        _plot_curves_best_learning("cart", best, split)
    return best


def _plot_curves_best_learning(name, pipe, split):
    """Curva de aprendizado do CART com os hiperparâmetros escolhidos (já regularizado):
    a de `_plot_curves` usa a árvore sem poda; ambas ficam salvas."""
    X, y = split["X_train"], split["y_train"]
    sizes, tr, te = learning_curve(pipe, X, y, train_sizes=np.linspace(0.1, 1.0, 6),
                                   cv=_cv(), scoring=SCORING, n_jobs=N_JOBS,
                                   shuffle=True, random_state=config.SEED)
    fig, ax = plt.subplots(figsize=(6, 4))
    for m, lab, c in ((tr, "Treino", "tab:blue"), (te, "Validação cruzada", "tab:orange")):
        ax.plot(sizes, m.mean(1), "o-", label=lab, color=c)
        ax.fill_between(sizes, m.mean(1) - m.std(1), m.mean(1) + m.std(1), alpha=0.15, color=c)
    ax.set(xlabel="Tamanho do conjunto de treino", ylabel="PR-AUC (average precision)",
           title="Curva de aprendizado — CART (hiperparâmetros escolhidos)")
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(FIG_DIR / f"base_{name}_aprendizado_podada.png", dpi=130); plt.close(fig)
    BEST[name]["gap_treino_cv_podada"] = float(tr[-1].mean() - te[-1].mean())


def fit_mlp(split: dict, quick: bool = False, diagnostics: bool = True) -> Pipeline:
    pipe = Pipeline([("pre", make_preprocessor("linear")),
                     ("model", MLPClassifier(early_stopping=True, max_iter=200,
                                             n_iter_no_change=10,
                                             random_state=config.SEED))])
    dist = {"model__hidden_layer_sizes": [(32,), (64, 32)],
            "model__alpha": loguniform(1e-5, 1e-1),
            "model__learning_rate_init": loguniform(1e-4, 1e-2)}
    search = RandomizedSearchCV(pipe, dist, n_iter=2 if quick else 12, cv=_cv(),
                                scoring=SCORING, n_jobs=N_JOBS, random_state=config.SEED)
    search.fit(split["X_train"], split["y_train"])
    _record("mlp", search)
    best = search.best_estimator_
    if diagnostics:
        alphas = np.logspace(-5, 1, 7)
        _plot_curves("mlp", best, split, "model__alpha", alphas,
                     "alpha (regularização L2)", "MLP", log_x=True)
    return best


BUILDERS = {"dummy": fit_dummy, "logistic": fit_logistic, "cart": fit_cart, "mlp": fit_mlp}


def run(split: dict) -> dict:
    models = {}
    for name, builder in BUILDERS.items():
        t0 = time.time()
        try:
            model = builder(split)
        except NotImplementedError:
            print(f"[models_base] {name}: TODO (pulado)")
            continue
        if model is None:
            continue
        save_model_outputs(name, model, split)
        models[name] = model
        if name in BEST:
            BEST[name]["tempo_s"] = round(time.time() - t0, 1)
        print(f"[models_base] {name}: ok ({time.time() - t0:.0f}s)")
    out = {k: v for k, v in BEST.items()}
    (config.RESULTS_DIR / "best_params_base.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False, default=str))
    return models
