"""ETAPA 2D — interpretabilidade (MDI, MDA, PDP, contraste com a logística) e custo computacional.

Protocolo: os modelos campeões (GBM e Random Forest) são RECONSTRUÍDOS com os hiperparâmetros
salvos em results/best_params_ensemble.json e ajustados SÓ no treino (sem refazer buscas).
MDA e PDP são calculados na VALIDAÇÃO. O conjunto de teste não é usado em nenhum ponto.
Saídas novas: results/interp_*.csv e results/figures/interp_*.png.

Uso: uv run python src/interpret.py
"""
import json
import pickle
import time

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

import config  # noqa: E402
import data  # noqa: E402
import split as split_mod  # noqa: E402
from evaluate import compute_metrics, load_predictions  # noqa: E402
from preprocess import make_preprocessor  # noqa: E402

N_JOBS = 4
FIG_DIR = config.RESULTS_DIR / "figures"
FEATURES = config.NUMERIC + config.CATEGORICAL


# ------------------------------------------------------------------ reconstrução
def _gbm_params(**kw) -> dict:
    """Cópia local de models_ensemble._gbm_params (não importamos para não acoplar)."""
    p = dict(n_jobs=N_JOBS, random_state=config.SEED, verbose=-1, deterministic=True,
             force_row_wise=True, subsample_freq=1, reg_lambda=1.0)
    p.update(kw)
    return p


def build_models() -> dict:
    """Os 6 pipelines (não ajustados) com os hiperparâmetros finais salvos em results/."""
    ens = json.loads((config.RESULTS_DIR / "best_params_ensemble.json").read_text())
    base = json.loads((config.RESULTS_DIR / "best_params_base.json").read_text())
    g = dict(ens["gbm"]["params"])
    n_est = g.pop("n_estimators")
    lg = {k.replace("model__", ""): v for k, v in base["logistic"]["best_params"].items()}
    ct = {k.replace("model__", ""): v for k, v in base["cart"]["best_params"].items()}
    ml = {k.replace("model__", ""): v for k, v in base["mlp"]["best_params"].items()}
    ml["hidden_layer_sizes"] = tuple(ml["hidden_layer_sizes"])
    return {
        "dummy": Pipeline([("pre", make_preprocessor("linear")),
                           ("model", DummyClassifier(strategy="prior"))]),
        "logistic": Pipeline([("pre", make_preprocessor("linear")),
                              ("model", LogisticRegression(solver="saga", max_iter=2000,
                                                           random_state=config.SEED, **lg))]),
        "cart": Pipeline([("pre", make_preprocessor("tree")),
                          ("model", DecisionTreeClassifier(random_state=config.SEED, **ct))]),
        "mlp": Pipeline([("pre", make_preprocessor("linear")),
                         ("model", MLPClassifier(early_stopping=True, max_iter=200,
                                                 n_iter_no_change=10,
                                                 random_state=config.SEED, **ml))]),
        "random_forest": Pipeline([("pre", make_preprocessor("tree")),
                                   ("clf", RandomForestClassifier(
                                       n_jobs=N_JOBS, random_state=config.SEED,
                                       **ens["random_forest"]["params"]))]),
        "gbm": Pipeline([("pre", make_preprocessor("ordinal")),
                         ("clf", lgb.LGBMClassifier(n_estimators=n_est, **_gbm_params(**g)))]),
    }


# ------------------------------------------------------------------ MDI
def original_feature(col_name: str) -> str:
    """'num__age' -> 'age'; 'cat__job_admin.' -> 'job'; 'cat__job' (ordinal) -> 'job'."""
    name = col_name.split("__", 1)[1]
    if name in FEATURES:
        return name
    for c in config.CATEGORICAL:
        if name.startswith(c + "_"):
            return c
    raise ValueError(f"coluna não reconhecida: {col_name}")


def aggregate_by_feature(names, values) -> pd.Series:
    """Soma valores de colunas transformadas (ex.: one-hot) por atributo original."""
    s = pd.Series(np.asarray(values, dtype=float), index=[original_feature(n) for n in names])
    return s.groupby(level=0).sum().reindex(FEATURES)


def mdi_by_feature(model: Pipeline) -> pd.Series:
    """MDI normalizada (soma 1) por atributo original. RF: redução média de impureza (Gini).
    GBM: ganho total das divisões (importance_type='gain'), análogo à impureza."""
    pre, clf = model.steps[0][1], model.steps[-1][1]
    imp = (clf.booster_.feature_importance(importance_type="gain")
           if isinstance(clf, lgb.LGBMClassifier) else clf.feature_importances_)
    s = aggregate_by_feature(pre.get_feature_names_out(), imp)
    return s / s.sum()


# ------------------------------------------------------------------ MDA
def permutation_importance_block(model, X: pd.DataFrame, y, features, n_repeats: int = 20,
                                 seed: int = config.SEED) -> pd.DataFrame:
    """MDA por atributo ORIGINAL: permuta a coluna do DataFrame ANTES do pré-processador
    (logo, as colunas one-hot de uma categórica são permutadas em bloco). Reporta a queda de
    PR-AUC e ROC-AUC (baseline - permutado): média e desvio sobre `n_repeats` permutações."""
    y = np.asarray(y)
    base_p = model.predict_proba(X)[:, 1]
    base = {"pr_auc": average_precision_score(y, base_p), "roc_auc": roc_auc_score(y, base_p)}
    rng = np.random.RandomState(seed)
    rows = []
    for f in features:
        Xp = X.copy()
        orig = X[f].to_numpy()
        d_pr, d_roc = [], []
        for _ in range(n_repeats):
            Xp[f] = orig[rng.permutation(len(orig))]
            p = model.predict_proba(Xp)[:, 1]
            d_pr.append(base["pr_auc"] - average_precision_score(y, p))
            d_roc.append(base["roc_auc"] - roc_auc_score(y, p))
        rows.append({"atributo": f, "mda_pr_auc_mean": np.mean(d_pr),
                     "mda_pr_auc_std": np.std(d_pr, ddof=1),
                     "mda_roc_auc_mean": np.mean(d_roc),
                     "mda_roc_auc_std": np.std(d_roc, ddof=1)})
    return pd.DataFrame(rows).set_index("atributo")


def importances_table(gbm, rf, split: dict, n_repeats: int = 20) -> pd.DataFrame:
    Xv, yv = split["X_val"], split["y_val"]
    mda_g = permutation_importance_block(gbm, Xv, yv, FEATURES, n_repeats)
    mda_r = permutation_importance_block(rf, Xv, yv, FEATURES, n_repeats)
    t = pd.DataFrame({"mdi": mdi_by_feature(gbm), "mdi_rf": mdi_by_feature(rf)})
    t = t.join(mda_g).join(mda_r.add_prefix("rf_"))
    t["mdi_rank"] = t["mdi"].rank(ascending=False, method="min").astype(int)
    t["mda_pr_auc_rank"] = t["mda_pr_auc_mean"].rank(ascending=False, method="min").astype(int)
    t["mda_roc_auc_rank"] = t["mda_roc_auc_mean"].rank(ascending=False, method="min").astype(int)
    t["mdi_rf_rank"] = t["mdi_rf"].rank(ascending=False, method="min").astype(int)
    t["rf_mda_pr_auc_rank"] = t["rf_mda_pr_auc_mean"].rank(ascending=False,
                                                           method="min").astype(int)
    t = t.sort_values("mda_pr_auc_mean", ascending=False)
    t.index.name = "atributo"
    t.reset_index().to_csv(config.RESULTS_DIR / "interp_importancias.csv", index=False)
    return t


def plot_mdi_vs_mda(t: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    t = t.sort_values("mda_pr_auc_mean")
    y = np.arange(len(t))
    h = 0.38
    fig, ax = plt.subplots(1, 2, figsize=(12, 6.5), sharey=True)
    ax[0].barh(y + h / 2, t["mdi"], h, label="GBM (ganho)", color="tab:blue")
    ax[0].barh(y - h / 2, t["mdi_rf"], h, label="Random Forest (Gini)", color="tab:green")
    ax[0].set(title="MDI (impureza/ganho), agregada por atributo",
              xlabel="Importância normalizada (soma = 1)")
    ax[1].barh(y + h / 2, t["mda_pr_auc_mean"], h, xerr=t["mda_pr_auc_std"], color="tab:blue",
               label="GBM")
    ax[1].barh(y - h / 2, t["rf_mda_pr_auc_mean"], h, xerr=t["rf_mda_pr_auc_std"],
               color="tab:green", label="Random Forest")
    ax[1].set(title="MDA (permutação em bloco) na validação",
              xlabel="Queda de PR-AUC ao permutar (média ± desvio, 20 repetições)")
    ax[0].set_yticks(y, t.index)
    for a in ax:
        a.grid(alpha=.3, axis="x")
        a.legend(loc="lower right")
    fig.suptitle("MDI vs MDA — atributos ordenados pela MDA do GBM")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "interp_mdi_vs_mda.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ PDP / ICE
def _grid(X: pd.DataFrame, f: str, n: int = 30):
    if f in config.CATEGORICAL:
        vals = X[f].value_counts().index.tolist()
        return vals
    q = np.unique(np.percentile(X[f].dropna(), np.linspace(5, 95, n)))
    return q.tolist()


def pdp_1d(model, X: pd.DataFrame, f: str, grid=None, ice_idx=None):
    """PDP de Friedman (manual): para cada valor g da grade, fixa X[f]=g em TODAS as linhas da
    validação e promedia predict_proba[:,1]. Se `ice_idx` for dado, devolve também as curvas
    ICE (mesmas linhas, sem promediar) dessas linhas. Equivalente a sklearn.inspection.
    partial_dependence(method='brute', response_method='predict_proba')."""
    grid = _grid(X, f) if grid is None else grid
    pdp, ice = [], []
    for g in grid:
        Xg = X.copy()
        Xg[f] = g
        p = model.predict_proba(Xg)[:, 1]
        pdp.append(p.mean())
        if ice_idx is not None:
            ice.append(p[ice_idx])
    return grid, np.array(pdp), (np.array(ice).T if ice_idx is not None else None)


def pdp_2d(model, X: pd.DataFrame, f1: str, f2: str, n: int = 12):
    g1, g2 = _grid(X, f1, n), _grid(X, f2, n)
    Z = np.zeros((len(g1), len(g2)))
    for i, a in enumerate(g1):
        for j, b in enumerate(g2):
            Xg = X.copy()
            Xg[f1], Xg[f2] = a, b
            Z[i, j] = model.predict_proba(Xg)[:, 1].mean()
    return g1, g2, Z


def describe_curve(xs, ys) -> str:
    """Descrição automática simples: monotonicidade, variação total e quebras de patamar."""
    ys = np.asarray(ys)
    d = np.diff(ys)
    rng_ = ys.max() - ys.min()
    if rng_ < 1e-9:
        return "plana"
    up, down = (d > 1e-4).sum(), (d < -1e-4).sum()
    mono = ("monotônica crescente" if down == 0 else "monotônica decrescente" if up == 0
            else "não monotônica")
    jump = np.abs(d).max() / (np.abs(d).sum() + 1e-12)
    return (f"{mono}; amplitude {rng_:.3f} (de {ys.min():.3f} a {ys.max():.3f}); "
            f"maior degrau concentra {jump:.0%} da variação total")


def plot_pdp(gbm, split: dict, top2: list, n_ice: int = 100) -> dict:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    Xv = split["X_val"]
    rng = np.random.RandomState(config.SEED)
    ice_idx = rng.choice(len(Xv), n_ice, replace=False)
    nrow = (len(top2) + 1) // 2
    fig, axes = plt.subplots(nrow, 2, figsize=(12, 4.5 * nrow), squeeze=False)
    desc = {}
    for ax, f in zip(axes.ravel(), top2):
        grid, pdp, ice = pdp_1d(gbm, Xv, f, ice_idx=ice_idx)
        if f in config.CATEGORICAL:
            order = np.argsort(-pdp)
            ax.bar(range(len(grid)), pdp[order], color="tab:blue")
            ax.set_xticks(range(len(grid)), [grid[i] for i in order], rotation=60, ha="right")
            ax.axhline(split["y_val"].mean(), color="gray", ls="--", label="prevalência (val)")
            ax.legend()
            desc[f] = ("categórica; " + ", ".join(f"{grid[i]}={pdp[i]:.3f}" for i in order[:3])
                       + " (maiores) ... " + ", ".join(f"{grid[i]}={pdp[i]:.3f}"
                                                       for i in order[-2:]) + " (menores)")
        else:
            for row in ice:
                ax.plot(grid, row, color="tab:blue", alpha=.07)
            ax.plot(grid, pdp, color="tab:red", lw=2.5, marker="o", ms=3, label="PDP (média)")
            ax.legend()
            desc[f] = describe_curve(grid, pdp)
        ax.set(xlabel=f, ylabel="P(y=1) prevista", title=f"PDP de '{f}' — GBM (validação)")
        ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "interp_pdp.png", dpi=150)
    plt.close(fig)
    return desc


def plot_pdp_interaction(gbm, split: dict, pairs=(("poutcome", "month"), ("balance", "age"))):
    fig, axes = plt.subplots(1, len(pairs), figsize=(7 * len(pairs), 5.5))
    for ax, (f1, f2) in zip(np.atleast_1d(axes), pairs):
        g1, g2, Z = pdp_2d(gbm, split["X_val"], f1, f2)
        im = ax.imshow(Z, aspect="auto", origin="lower", cmap="viridis")
        ax.set_xticks(range(len(g2)), [f"{v:.0f}" if not isinstance(v, str) else v for v in g2],
                      rotation=60, ha="right")
        ax.set_yticks(range(len(g1)), [f"{v:.0f}" if not isinstance(v, str) else v for v in g1])
        ax.set(xlabel=f2, ylabel=f1, title=f"PDP 2D: {f1} × {f2} (GBM, validação)")
        fig.colorbar(im, ax=ax, label="P(y=1) prevista")
        if f1 in config.CATEGORICAL and f2 in config.CATEGORICAL:
            for i in range(len(g1)):
                for j in range(len(g2)):
                    ax.text(j, i, f"{Z[i, j]:.2f}", ha="center", va="center", color="w",
                            fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "interp_pdp_interacao.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ logística vs GBM
def logistic_vs_gbm(importances: pd.DataFrame) -> tuple[pd.DataFrame, float, float]:
    """Compara |coef| agregado por atributo original (logística padronizada L1) com a MDA do GBM."""
    c = pd.read_csv(config.RESULTS_DIR / "logistic_coefs.csv")
    c["atributo"] = c["feature"].map(original_feature)
    agg = c.assign(abs_coef=c["coef"].abs()).groupby("atributo")["abs_coef"].sum()
    t = pd.DataFrame({"abs_coef_agregado": agg.reindex(FEATURES),
                      "mda_pr_auc_gbm": importances["mda_pr_auc_mean"].reindex(FEATURES)})
    t["rank_logistica"] = t["abs_coef_agregado"].rank(ascending=False, method="min").astype(int)
    t["rank_mda_gbm"] = t["mda_pr_auc_gbm"].rank(ascending=False, method="min").astype(int)
    t["dif_rank"] = t["rank_logistica"] - t["rank_mda_gbm"]  # >0: GBM dá mais importância
    t["concordancia"] = np.where(t["dif_rank"].abs() <= 2, "concorda", np.where(
        t["dif_rank"] > 0, "GBM valoriza mais", "logística valoriza mais"))
    t = t.sort_values("rank_mda_gbm")
    t.index.name = "atributo"
    rho, p = spearmanr(t["abs_coef_agregado"], t["mda_pr_auc_gbm"])
    t.reset_index().to_csv(config.RESULTS_DIR / "interp_logistica_vs_gbm.csv", index=False)
    return t, float(rho), float(p)


def plot_coef_vs_mda(t: pd.DataFrame, rho: float) -> None:
    t = t.sort_values("rank_mda_gbm", ascending=False)
    y = np.arange(len(t))
    fig, ax = plt.subplots(1, 2, figsize=(12, 6.5), sharey=True)
    ax[0].barh(y, t["abs_coef_agregado"], color="tab:orange")
    ax[0].set(title="Logística: Σ|coef| padronizado por atributo", xlabel="Σ|coeficiente|")
    ax[1].barh(y, t["mda_pr_auc_gbm"], color="tab:blue")
    ax[1].set(title="GBM: MDA (queda de PR-AUC, validação)", xlabel="Queda de PR-AUC")
    ax[0].set_yticks(y, [f"{a} (#{r})" for a, r in zip(t.index, t["rank_logistica"])])
    ax[1].set_yticks(y, [f"{a} (#{r})" for a, r in zip(t.index, t["rank_mda_gbm"])])
    for a in ax:
        a.grid(alpha=.3, axis="x")
        a.tick_params(labelleft=True)
    fig.suptitle(f"Ranking da logística vs ranking do GBM (Spearman ρ = {rho:.2f})")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "interp_coef_vs_mda.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ custo computacional
def computational_cost(models: dict, split: dict, n_fit: int = 3, n_lat: int = 200) -> pd.DataFrame:
    """Treino (média de n_fit ajustes no treino completo), latência de 1 linha (mediana de
    n_lat chamadas de predict_proba sobre o Pipeline completo, incluindo pré-processamento),
    vazão em lote de 1000 linhas (mediana de 5) e tamanho do pickle do último ajuste."""
    from sklearn.base import clone
    Xt, yt, Xv = split["X_train"], split["y_train"], split["X_val"]
    batch = Xv.iloc[:1000]
    rows = []
    for name, pipe in models.items():
        times = []
        for _ in range(n_fit):
            m = clone(pipe)
            t0 = time.perf_counter()
            m.fit(Xt, yt)
            times.append(time.perf_counter() - t0)
        m.predict_proba(Xv.iloc[[0]])  # aquecimento
        lat = []
        for i in range(n_lat):
            row = Xv.iloc[[i]]
            t0 = time.perf_counter()
            m.predict_proba(row)
            lat.append((time.perf_counter() - t0) * 1e3)
        tb = []
        for _ in range(5):
            t0 = time.perf_counter()
            m.predict_proba(batch)
            tb.append(time.perf_counter() - t0)
        rows.append({"modelo": name, "treino_s_media": np.mean(times),
                     "treino_s_std": np.std(times, ddof=1),
                     "latencia_1linha_ms_mediana": np.median(lat),
                     "latencia_1linha_ms_p95": np.percentile(lat, 95),
                     "lote_1000_ms": np.median(tb) * 1e3,
                     "vazao_linhas_por_s": 1000 / np.median(tb),
                     "tamanho_pickle_kb": len(pickle.dumps(m)) / 1024})
    df = pd.DataFrame(rows)
    df.to_csv(config.RESULTS_DIR / "interp_custo_computacional.csv", index=False)
    return df


# ------------------------------------------------------------------ main
def main() -> None:
    t_start = time.time()
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    X, y = data.load_clean()
    split = split_mod.load_split(X, y)
    models = build_models()

    # 0) reconstrução dos campeões e conferência com as predições salvas
    for name in ("gbm", "random_forest"):
        models[name].fit(split["X_train"], split["y_train"])
    rec = []
    for name in ("gbm", "random_forest"):
        p_new = models[name].predict_proba(split["X_val"])[:, 1]
        p_old = load_predictions(name, "val").loc[split["X_val"].index].values
        m_new, m_old = (compute_metrics(split["y_val"], p)["pr_auc"] for p in (p_new, p_old))
        rec.append({"modelo": name, "pr_auc_val_reconstruido": m_new, "pr_auc_val_salvo": m_old,
                    "dif_abs": abs(m_new - m_old), "max_dif_proba": np.abs(p_new - p_old).max()})
        print(f"[reconstrução] {name}: PR-AUC val reconstruído {m_new:.4f} vs salvo {m_old:.4f} "
              f"(máx|Δp| = {rec[-1]['max_dif_proba']:.2e})")
    pd.DataFrame(rec).to_csv(config.RESULTS_DIR / "interp_reconstrucao.csv", index=False)
    gbm, rf = models["gbm"], models["random_forest"]

    # 1) MDI vs MDA
    t0 = time.time()
    imp = importances_table(gbm, rf, split)
    plot_mdi_vs_mda(imp)
    print(f"\n== MDI vs MDA (GBM; validação) [{time.time() - t0:.0f}s] ==")
    cols = ["mdi", "mdi_rank", "mda_pr_auc_mean", "mda_pr_auc_std", "mda_pr_auc_rank",
            "mda_roc_auc_mean", "mdi_rf", "rf_mda_pr_auc_mean", "rf_mda_pr_auc_rank"]
    print(imp[cols].round(4).to_string())
    rho_g = spearmanr(imp["mdi"], imp["mda_pr_auc_mean"])[0]
    rho_r = spearmanr(imp["mdi_rf"], imp["rf_mda_pr_auc_mean"])[0]
    print(f"Spearman MDI×MDA: GBM {rho_g:.2f}; RF {rho_r:.2f}")

    # 2) PDP
    top2 = imp.index[:2].tolist()
    # extra: os 2 contínuos mais importantes (se os top-2 forem categóricos, falta curva numérica)
    nums = [f for f in imp.index if f in config.NUMERIC and f not in top2][:2]
    desc = plot_pdp(gbm, split, top2 + nums)
    print(f"\n== PDP (top-2 MDA: {top2}; extras numéricos: {nums}) ==")
    for f, d in desc.items():
        print(f"  {f}: {d}")
    plot_pdp_interaction(gbm, split)

    # 3) logística vs GBM
    tab, rho, p = logistic_vs_gbm(imp)
    plot_coef_vs_mda(tab, rho)
    print(f"\n== Logística vs GBM: Spearman ρ = {rho:.2f} (p = {p:.3f}) ==")
    print(tab.round(4).to_string())

    # 4) custo
    print("\n== Custo computacional ==")
    cost = computational_cost(build_models(), split)
    print(cost.round(3).to_string(index=False))
    print(f"\nTempo total: {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
