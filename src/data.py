"""Download, limpeza e relatório de sanidade do Bank Marketing."""
import hashlib
import io
import urllib.request
import zipfile

import pandas as pd

import config


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_raw() -> None:
    """Baixa bank-full.csv da UCI se ainda não existir. Confere SHA256 se fixado."""
    if not config.RAW_CSV.exists():
        config.RAW_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Baixando {config.DATA_URL} ...")
        with urllib.request.urlopen(config.DATA_URL, timeout=60) as r:
            outer = zipfile.ZipFile(io.BytesIO(r.read()))
        inner = zipfile.ZipFile(io.BytesIO(outer.read("bank.zip")))
        config.RAW_CSV.write_bytes(inner.read("bank-full.csv"))
    digest = _sha256(config.RAW_CSV)
    if config.RAW_SHA256 is None:
        print(f"[aviso] RAW_SHA256 não fixado em config.py. SHA256 atual: {digest}")
    elif digest != config.RAW_SHA256:
        raise RuntimeError(f"SHA256 inesperado para {config.RAW_CSV}: {digest}")


def load_clean() -> tuple[pd.DataFrame, pd.Series]:
    """Carrega e limpa os dados. Retorna (X, y) com índice 0..N-1.

    Decisões (documentar no relatório):
      - `duration` removida (só conhecida após a ligação -> vazamento);
      - `pdays == -1` significa "nunca contatado": vira NaN + indicador `prev_contacted`
        (a imputação da mediana ocorre dentro do Pipeline, só com dados de treino);
      - "unknown" mantido como categoria própria.
    """
    df = pd.read_csv(config.RAW_CSV, sep=";")
    y = (df[config.TARGET] == "yes").astype(int).rename(config.TARGET)
    X = df.drop(columns=[config.TARGET] + config.LEAKY_COLUMNS)

    X["prev_contacted"] = (X["pdays"] != -1).astype(int)
    X["pdays"] = X["pdays"].where(X["pdays"] != -1)

    for c in config.CATEGORICAL:
        X[c] = X[c].fillna("unknown").astype(str)
    X = X[config.NUMERIC + config.CATEGORICAL]
    return X.reset_index(drop=True), y.reset_index(drop=True)


def sanity_report(X: pd.DataFrame, y: pd.Series) -> str:
    """Relatório de sanidade (Seção 1 do relatório). Salva em results/sanity.txt."""
    lines = [f"N = {len(X):,} instâncias, d = {X.shape[1]} atributos "
             f"({len(config.NUMERIC)} numéricos, {len(config.CATEGORICAL)} categóricos)",
             f"Alvo: {y.mean():.4f} positivos ({int(y.sum()):,}) vs {1 - y.mean():.4f} negativos",
             "", "Valores faltantes por coluna (após tratamento de pdays):"]
    na = X.isna().sum()
    lines += [f"  {c:15s} {n:7d} ({n / len(X):.1%})" for c, n in na[na > 0].items()] or ["  nenhum"]
    lines += ["", "Ocorrências de 'unknown' (mantidas como categoria):"]
    for c in config.CATEGORICAL:
        n = int((X[c] == "unknown").sum())
        if n:
            lines.append(f"  {c:15s} {n:7d} ({n / len(X):.1%})")
    lines += ["", "Resumo numérico:", X[config.NUMERIC].describe().T.round(2).to_string(),
              "", "Anomalias óbvias:",
              f"  balance < 0: {(X['balance'] < 0).sum():,} clientes (saldo negativo é plausível: cheque especial)",
              f"  campaign > 20: {(X['campaign'] > 20).sum():,} (cauda longa; considerar robustez)",
              f"  linhas duplicadas: {int(X.duplicated().sum())}"]
    text = "\n".join(lines)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "sanity.txt").write_text(text + "\n", encoding="utf-8")
    return text
