"""Configuração global do projeto (única fonte de verdade para caminhos, seed e colunas)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR
RAW_CSV = DATA_DIR / "bank-full.csv"
SPLITS_JSON = DATA_DIR / "splits.json"
RESULTS_DIR = ROOT / "results"
PREDS_DIR = RESULTS_DIR / "preds"

SEED = 42

# Dataset: UCI Bank Marketing (id 222)
DATA_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
# SHA256 do bank-full.csv. Fixado no primeiro download (None = ainda não fixado).
RAW_SHA256: str | None = "d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d"

TARGET = "y"
LEAKY_COLUMNS = ["duration"]  # só conhecida após a ligação -> vazamento

NUMERIC = ["age", "balance", "day", "campaign", "pdays", "previous", "prev_contacted"]
CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan",
               "contact", "month", "poutcome"]

# Divisão treino/validação/teste (fixa e versionada em data/splits.json)
VAL_SIZE = 0.20
TEST_SIZE = 0.20

# Matriz de custos (decidida em 2026-11-29): limiar de Bayes t* = C_FP/(C_FP+C_FN) = 1/6.
# Interpretação: ligar para um cliente que não assina custa C_FP;
# deixar de ligar para quem assinaria custa C_FN.
C_FP = 1.0
C_FN = 5.0
