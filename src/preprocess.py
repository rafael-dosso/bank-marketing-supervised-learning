"""Pré-processamento. SEMPRE usar dentro de um Pipeline: o ajuste ocorre só no treino
(sem vazamento de dados para validação/teste)."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

import config


def make_preprocessor(kind: str) -> ColumnTransformer:
    """kind:
    - "linear":  mediana + padronização; one-hot  (logística, MLP)
    - "tree":    mediana, sem escala; one-hot     (CART, Random Forest)
    - "ordinal": mediana, sem escala; ordinal     (HistGradientBoosting/LightGBM)
    """
    if kind == "linear":
        num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    elif kind in ("tree", "ordinal"):
        num = Pipeline([("imp", SimpleImputer(strategy="median"))])
    else:
        raise ValueError(f"kind desconhecido: {kind}")

    if kind == "ordinal":
        cat = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    else:
        cat = OneHotEncoder(handle_unknown="ignore")
    return ColumnTransformer([("num", num, config.NUMERIC), ("cat", cat, config.CATEGORICAL)])
