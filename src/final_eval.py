"""Etapa 2C: avaliação final no TESTE (bootstrap, calibração, limiar de Bayes, campeão).

Entradas: apenas results/preds/*.csv, rótulos (data.load_clean + split.load_split) e
config.C_FP/C_FN. Nenhum modelo é retreinado.

REGRA DE OURO: o teste NÃO influencia nenhuma escolha. Calibradores (Platt/isotônica), a
versão calibrada usada na decisão e o limiar empírico são ajustados SOMENTE com as predições
de VALIDAÇÃO; o teste só é usado para avaliar, uma vez.
Saídas novas: results/final_*.csv e results/figures/final_*.png.
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, log_loss,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold

import config
import data
import split as split_mod

MODELS = ["gbm", "random_forest", "mlp", "cart", "logistic", "dummy"]
CAL_MODELS = ["gbm", "random_forest", "mlp", "logistic", "cart"]
NOMES = {"gbm": "GBM", "random_forest": "Random Forest", "mlp": "MLP", "cart": "CART",
         "logistic": "Logística", "dummy": "Dummy"}
N_BOOT = 1000
METRICS = ["pr_auc", "roc_auc", "brier", "log_loss", "f1", "precision", "recall"]
FIG_DIR = config.RESULTS_DIR / "figures"
EPS = 1e-6


# ----------------------------------------------------------------------------- utilidades
def load_preds(y_val: pd.Series, y_test: pd.Series) -> dict:
    """Lê as predições e confere que os índices são idênticos aos dos rótulos (mesma ordem)."""
    out = {}
    for m in MODELS:
        for s, y in (("val", y_val), ("test", y_test)):
            df = pd.read_csv(config.PREDS_DIR / f"{m}_{s}.csv")
            if not np.array_equal(df["index"].values, y.index.values):
                raise ValueError(f"índices desalinhados em {m}_{s}")
            out[(m, s)] = df["proba"].values.astype(float)
    return out


def point_metrics(y, p, thr=0.5) -> dict:
    pred = (p >= thr).astype(int)
    return {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
            "brier": brier_score_loss(y, p), "log_loss": log_loss(y, p, labels=[0, 1]),
            "f1": f1_score(y, pred, zero_division=0),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0)}


def bootstrap_indices(n: int, n_boot: int, seed: int = config.SEED) -> np.ndarray:
    """Matriz (n_boot, n) de índices; a MESMA para todos os modelos."""
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def percentile_ci(x, alpha: float = 0.05):
    x = np.asarray(x, dtype=float)
    return float(np.percentile(x, 100 * alpha / 2)), float(np.percentile(x, 100 * (1 - alpha / 2)))


def bootstrap_metrics(y, p, idx, metrics=METRICS) -> pd.DataFrame:
    """Métricas por reamostra (linhas) — reamostras sem uma das classes são impossíveis aqui
    (n grande), mas pulamos por segurança com NaN."""
    rows = []
    for ix in idx:
        yb, pb = y[ix], p[ix]
        if yb.min() == yb.max():
            rows.append({m: np.nan for m in metrics})
            continue
        rows.append({k: v for k, v in point_metrics(yb, pb).items() if k in metrics})
    return pd.DataFrame(rows)


def bayes_threshold(c_fp: float = config.C_FP, c_fn: float = config.C_FN) -> float:
    return c_fp / (c_fp + c_fn)


def confusion_cost(y, p, thr, c_fp=config.C_FP, c_fn=config.C_FN) -> dict:
    """Custo médio por cliente = (C_FP*FP + C_FN*FN)/N, mais FP, FN, precisão, recall, F1."""
    pred = np.asarray(p) >= thr
    y = np.asarray(y).astype(bool)
    fp, fn, tp = int((pred & ~y).sum()), int((~pred & y).sum()), int((pred & y).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"custo": (c_fp * fp + c_fn * fn) / len(y), "FP": fp, "FN": fn,
            "precisao": prec, "recall": rec, "f1": f1}


def optimal_threshold(y, p, c_fp=config.C_FP, c_fn=config.C_FN, grid=None) -> float:
    """Limiar que minimiza o custo médio (usar SOMENTE em dados de validação)."""
    grid = np.linspace(0.005, 0.95, 190) if grid is None else grid
    costs = [confusion_cost(y, p, t, c_fp, c_fn)["custo"] for t in grid]
    return float(grid[int(np.argmin(costs))])  # empate: menor limiar


def ece_score(y, p, n_bins: int = 10) -> float:
    """ECE com faixas por quantis (mesma quantidade de pontos por faixa)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    order = np.argsort(p, kind="stable")
    ece = 0.0
    for b in np.array_split(order, n_bins):
        ece += len(b) / len(y) * abs(y[b].mean() - p[b].mean())
    return float(ece)


def reliability(y, p, n_bins: int = 10):
    y, p = np.asarray(y, float), np.asarray(p, float)
    order = np.argsort(p, kind="stable")
    bins = np.array_split(order, n_bins)
    return (np.array([p[b].mean() for b in bins]), np.array([y[b].mean() for b in bins]))


# ----------------------------------------------------------------------------- calibração
def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_calibrator(kind: str, p_val, y_val):
    """Ajusta o calibrador SOMENTE em (p_val, y_val). Retorna função proba -> proba calibrada."""
    if kind == "platt":
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p_val), y_val)
        return lambda p: lr.predict_proba(_logit(p))[:, 1]
    if kind == "isotonica":
        iso = IsotonicRegression(y_min=EPS, y_max=1 - EPS, out_of_bounds="clip").fit(p_val, y_val)
        return lambda p: iso.predict(p)
    raise ValueError(kind)


def choose_version(p_val, y_val) -> str:
    """Escolhe bruta/platt/isotônica por log-loss em CV de 5 partes DENTRO da validação."""
    y_val = np.asarray(y_val)
    oof = {k: np.zeros(len(y_val)) for k in ("bruta", "platt", "isotonica")}
    skf = StratifiedKFold(5, shuffle=True, random_state=config.SEED)
    for tr, te in skf.split(p_val, y_val):
        oof["bruta"][te] = p_val[te]
        for k in ("platt", "isotonica"):
            oof[k][te] = fit_calibrator(k, p_val[tr], y_val[tr])(p_val[te])
    scores = {k: log_loss(y_val, np.clip(v, EPS, 1 - EPS), labels=[0, 1]) for k, v in oof.items()}
    return min(scores, key=scores.get)


# ----------------------------------------------------------------------------- etapas
def step1_test_table(y_test, preds, idx) -> pd.DataFrame:
    yt = y_test.values
    rows, boots = [], {}
    for m in MODELS:
        p = preds[(m, "test")]
        boots[m] = bootstrap_metrics(yt, p, idx)
        pt = point_metrics(yt, p)
        row = {"modelo": m}
        for k in METRICS:
            lo, hi = percentile_ci(boots[m][k].dropna())
            row[k] = pt[k]
            row[f"{k}_boot_media"] = boots[m][k].mean()
            row[f"{k}_ic_inf"], row[f"{k}_ic_sup"] = lo, hi
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(config.RESULTS_DIR / "final_test_metrics.csv", index=False)
    return df, boots


def step2_paired(boots, y_test, preds) -> pd.DataFrame:
    rows = []
    for other in ("random_forest", "logistic"):
        for k in ("pr_auc", "roc_auc"):
            d = (boots["gbm"][k] - boots[other][k]).dropna()
            lo, hi = percentile_ci(d)
            obs = (point_metrics(y_test.values, preds[("gbm", "test")])[k]
                   - point_metrics(y_test.values, preds[(other, "test")])[k])
            rows.append({"comparacao": f"gbm - {other}", "metrica": k, "dif_observada": obs,
                         "dif_boot_media": d.mean(), "ic_inf": lo, "ic_sup": hi,
                         "frac_gbm_vence": float((d > 0).mean()),
                         "ic_exclui_zero": bool(lo > 0 or hi < 0)})
    df = pd.DataFrame(rows)
    df.to_csv(config.RESULTS_DIR / "final_paired.csv", index=False)
    return df


def step3_curves(y_test, preds):
    yt = y_test.values
    fig, ax = plt.subplots(figsize=(6, 5))
    for m in MODELS:
        fpr, tpr, _ = roc_curve(yt, preds[(m, "test")])
        ax.plot(fpr, tpr, label=f"{NOMES[m]} (AUC={roc_auc_score(yt, preds[(m, 'test')]):.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.set(xlabel="Taxa de falsos positivos", ylabel="Taxa de verdadeiros positivos",
           title="Curvas ROC no teste")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "final_roc.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    for m in MODELS:
        if m == "dummy":  # curva degenerada (reta de (0,1) a (1,prevalência)); só a linha de base
            continue
        pr, rc, _ = precision_recall_curve(yt, preds[(m, "test")])
        ax.plot(rc, pr, label=f"{NOMES[m]} (PR-AUC={average_precision_score(yt, preds[(m, 'test')]):.3f})")
    ax.axhline(yt.mean(), color="k", ls=":", lw=0.8, label=f"Prevalência ({yt.mean():.3f})")
    ax.set(xlabel="Revocação", ylabel="Precisão", title="Curvas Precisão-Revocação no teste")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "final_pr.png", dpi=150); plt.close(fig)


def step4_calibration(y_val, y_test, preds):
    """Retorna (tabela, dict de probabilidades calibradas {(modelo, versão): (val, teste)})."""
    yv, yt = y_val.values, y_test.values
    rows, cal = [], {}
    for m in CAL_MODELS:
        pv, pt = preds[(m, "val")], preds[(m, "test")]
        cal[(m, "bruta")] = (pv, pt)
        for kind in ("platt", "isotonica"):
            f = fit_calibrator(kind, pv, yv)  # ajustado só na validação
            cal[(m, kind)] = (f(pv), f(pt))
        for ver in ("bruta", "platt", "isotonica"):
            v, t = cal[(m, ver)]
            rows.append({"modelo": m, "versao": ver,
                         "brier_teste": brier_score_loss(yt, t),
                         "log_loss_teste": log_loss(yt, np.clip(t, EPS, 1 - EPS), labels=[0, 1]),
                         "ece_teste": ece_score(yt, t), "ece_val": ece_score(yv, v)})
    df = pd.DataFrame(rows)
    df["versao_escolhida_val"] = df["modelo"].map(
        {m: choose_version(preds[(m, "val")], yv) for m in CAL_MODELS})
    df.to_csv(config.RESULTS_DIR / "final_calibracao.csv", index=False)

    fig, axes = plt.subplots(1, 5, figsize=(20, 4.2), sharex=True, sharey=True)
    for ax, m in zip(axes, CAL_MODELS):
        mp, fp_ = reliability(yt, preds[(m, "test")])
        ax.plot([0, 1], [0, 1], "k:", lw=0.8)
        ax.plot(mp, fp_, "o-", label="bruta")
        ece = ece_score(yt, preds[(m, "test")])
        ax.set(title=f"{NOMES[m]} (ECE={ece:.3f})", xlabel="Probabilidade prevista média")
        if m in ("cart", "mlp"):
            for kind, c in (("platt", "tab:green"), ("isotonica", "tab:red")):
                mp, fp_ = reliability(yt, cal[(m, kind)][1])
                ax.plot(mp, fp_, "s--", color=c, ms=3, label=kind)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(fontsize=8)
    axes[0].set_ylabel("Fração observada de positivos")
    fig.suptitle("Diagramas de confiabilidade no teste (10 faixas por quantis)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "final_calibracao.png", dpi=150); plt.close(fig)
    return df, cal


def step5_decision(y_val, y_test, preds, cal, cal_table):
    yv, yt = y_val.values, y_test.values
    n_pos, n = yt.sum(), len(yt)
    c_never = config.C_FN * n_pos / n
    c_all = config.C_FP * (n - n_pos) / n
    t_bayes = bayes_threshold()
    rows = []
    for m in MODELS:
        ver = ("bruta" if m == "dummy" else
               cal_table.loc[cal_table.modelo == m, "versao_escolhida_val"].iloc[0])
        pv, pt = cal[(m, ver)] if m != "dummy" else (preds[(m, "val")], preds[(m, "test")])
        t_emp = optimal_threshold(yv, pv)
        base = confusion_cost(yt, pt, 0.5)["custo"]
        for nome, t in (("ingenuo_0.5", 0.5), ("bayes_1/6", t_bayes), ("empirico_val", t_emp)):
            r = confusion_cost(yt, pt, t)
            rows.append({"modelo": m, "versao_prob": ver, "regra": nome, "limiar": t,
                         "custo_teste": r["custo"], "FP": r["FP"], "FN": r["FN"],
                         "precisao": r["precisao"], "recall": r["recall"], "f1": r["f1"],
                         "custo_val": confusion_cost(yv, pv, t)["custo"],
                         "economia_vs_0.5": 1 - r["custo"] / base,
                         "economia_vs_nunca_ligar": 1 - r["custo"] / c_never,
                         "economia_vs_ligar_todos": 1 - r["custo"] / c_all})
    df = pd.DataFrame(rows)
    df.to_csv(config.RESULTS_DIR / "final_decisao.csv", index=False)

    # curva custo x limiar
    grid = np.linspace(0.01, 0.95, 95)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, (nome, y, which) in zip(axes, (("validação", yv, 0), ("teste", yt, 1))):
        for m in ("gbm", "random_forest", "mlp", "cart", "logistic"):
            ver = cal_table.loc[cal_table.modelo == m, "versao_escolhida_val"].iloc[0]
            p = cal[(m, ver)][which]
            ax.plot(grid, [confusion_cost(y, p, t)["custo"] for t in grid],
                    label=f"{NOMES[m]} ({ver})")
        ax.axvline(t_bayes, color="k", ls="--", lw=0.8, label="t* de Bayes = 1/6")
        ax.axvline(0.5, color="gray", ls=":", lw=0.8, label="0,5")
        ax.axhline(config.C_FN * y.mean(), color="r", ls=":", lw=0.8, label="nunca ligar")
        ax.set(title=f"Custo esperado por cliente — {nome}", xlabel="Limiar")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("Custo médio por cliente")
    fig.tight_layout(); fig.savefig(FIG_DIR / "final_custo_limiar.png", dpi=150); plt.close(fig)

    # sensibilidade de t* a C_FN (campeão, versão escolhida na validação)
    ver = cal_table.loc[cal_table.modelo == "gbm", "versao_escolhida_val"].iloc[0]
    pv, pt = cal[("gbm", ver)]
    srows = []
    for cfn in (2, 3, 5, 10):
        t = bayes_threshold(config.C_FP, cfn)
        te = optimal_threshold(yv, pv, config.C_FP, cfn)
        rb, re_, r5 = (confusion_cost(yt, pt, x, config.C_FP, cfn) for x in (t, te, 0.5))
        srows.append({"C_FN": cfn, "t_bayes": t, "t_empirico_val": te,
                      "custo_teste_bayes": rb["custo"], "custo_teste_empirico": re_["custo"],
                      "custo_teste_0.5": r5["custo"],
                      "custo_nunca_ligar": cfn * n_pos / n, "custo_ligar_todos": c_all,
                      "versao_prob": ver})
    sens = pd.DataFrame(srows)
    sens.to_csv(config.RESULTS_DIR / "final_sensibilidade_cfn.csv", index=False)
    return df, sens, (c_never, c_all)


def step6_champion(met_val, tbl, paired):
    champ = max(MODELS, key=lambda m: met_val[m])
    order_val = sorted(MODELS, key=lambda m: -met_val[m])
    order_test = tbl.sort_values("pr_auc", ascending=False)["modelo"].tolist()
    p = paired[(paired.comparacao == "gbm - random_forest") & (paired.metrica == "pr_auc")].iloc[0]
    return champ, order_val, order_test, p


# ----------------------------------------------------------------------------- principal
def main():
    t0 = time.time()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    X, y = data.load_clean()
    sp = split_mod.load_split(X, y)
    y_val, y_test = sp["y_val"], sp["y_test"]
    preds = load_preds(y_val, y_test)
    idx = bootstrap_indices(len(y_test), N_BOOT)

    tbl, boots = step1_test_table(y_test, preds, idx)
    paired = step2_paired(boots, y_test, preds)
    step3_curves(y_test, preds)
    cal_table, cal = step4_calibration(y_val, y_test, preds)
    dec, sens, (c_never, c_all) = step5_decision(y_val, y_test, preds, cal, cal_table)
    met_val = {m: average_precision_score(y_val.values, preds[(m, "val")]) for m in MODELS}
    champ, ov, ot, pr = step6_champion(met_val, tbl, paired)

    pd.set_option("display.width", 200, "display.max_columns", 30)
    print(f"\n=== TESTE: N={len(y_test)}, prevalência={y_test.mean():.4f}, {N_BOOT} reamostras ===")
    show = tbl[["modelo"]].copy()
    for k in METRICS:
        show[k] = [f"{r[k]:.3f} [{r[k+'_ic_inf']:.3f},{r[k+'_ic_sup']:.3f}]" for _, r in tbl.iterrows()]
    print(show.to_string(index=False))
    print("\n=== PAREADO (GBM menos outro) ===")
    print(paired.round(4).to_string(index=False))
    print("\n=== CALIBRAÇÃO (teste) ===")
    print(cal_table.round(4).to_string(index=False))
    print(f"\n=== DECISÃO (teste); nunca ligar={c_never:.4f}, ligar todos={c_all:.4f} ===")
    print(dec.drop(columns=["custo_val"]).round(4).to_string(index=False))
    print("\n=== SENSIBILIDADE de t* a C_FN (GBM) ===")
    print(sens.round(4).to_string(index=False))
    print(f"\n=== CAMPEÃO ===\nPR-AUC val: {', '.join(f'{m}={met_val[m]:.4f}' for m in ov)}")
    print(f"Campeão (PR-AUC validação): {NOMES[champ]}")
    print(f"Ordem no teste (PR-AUC): {' > '.join(NOMES[m] for m in ot)}")
    ind = pr.ic_exclui_zero
    print(f"GBM - RF (PR-AUC teste): {pr.dif_observada:+.4f}, IC95% [{pr.ic_inf:+.4f}, {pr.ic_sup:+.4f}], "
          f"GBM vence em {pr.frac_gbm_vence:.1%} das reamostras -> "
          f"{'diferença distinguível' if ind else 'estatisticamente indistinguível'}")
    print(f"\nTempo: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
