"""Divisão estratificada treino/validação/teste, fixa e versionada.

Protocolo combinado:
  - busca de hiperparâmetros: CV estratificado de 5 partes SOMENTE no treino;
  - validação: comparar modelos, calibrar, escolher limiar;
  - teste: usado uma única vez na avaliação final (Etapa 2).
Limitação para o relatório: as linhas do bank-full são cronológicas (2008-2010), mas sem
coluna de data/ano; usamos divisão aleatória estratificada.
"""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config


def make_split(y: pd.Series, force: bool = False) -> dict:
    """Cria data/splits.json. Não sobrescreve se já existir (a menos que force=True)."""
    if config.SPLITS_JSON.exists() and not force:
        return json.loads(config.SPLITS_JSON.read_text())
    idx = np.arange(len(y))
    rest, test = train_test_split(idx, test_size=config.TEST_SIZE, stratify=y,
                                  random_state=config.SEED)
    val_frac = config.VAL_SIZE / (1 - config.TEST_SIZE)
    train, val = train_test_split(rest, test_size=val_frac, stratify=y.iloc[rest],
                                  random_state=config.SEED)
    part = {"train": sorted(train.tolist()), "val": sorted(val.tolist()),
            "test": sorted(test.tolist())}
    info = {"seed": config.SEED, "n": len(y),
            "pos_rate": {k: float(y.iloc[v].mean()) for k, v in part.items()}, **part}
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.SPLITS_JSON.write_text(json.dumps(info))
    return info


def load_split(X: pd.DataFrame, y: pd.Series) -> dict:
    """Retorna X_train, y_train, X_val, y_val, X_test, y_test (índices originais preservados)."""
    info = make_split(y)
    assert info["n"] == len(y), "splits.json incompatível com os dados atuais"
    out = {}
    for name in ("train", "val", "test"):
        ix = info[name]
        out[f"X_{name}"], out[f"y_{name}"] = X.iloc[ix], y.iloc[ix]
    return out
