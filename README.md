# Projeto Final — MC886 (Aprendizado de Máquina Supervisionado)

Bank Marketing (UCI 222): prever se o cliente assina um depósito a prazo.
`duration` foi removida (só é conhecida após a ligação → vazamento).

## Reprodução
```bash
# 0. Só no macOS: o LightGBM precisa do OpenMP do Homebrew
brew install libomp

# 1. Sincronizar o ambiente com o lockfile determinístico
uv sync

# 2. Reproduz TODOS os resultados (~15–50 min, conforme a máquina)
uv run python src/main.py

# 3. Testes
uv run pytest

# 4. (Opcional) Jupyter Lab para explorar os resultados; o pipeline todo está em src/
uv run --with jupyter jupyter lab
```
`main.py` encadeia: dados/sanidade → gate → divisão → `base` → `ensemble` → `final` (avaliação no
teste, IC bootstrap, calibração, limiar de Bayes, ~3 min) → `interp` (MDI/MDA, PDP, custo
computacional, ~4 min) → `robustez` (5 outras divisões, Tabela 4b do relatório) → `vazamento`
(efeito de `duration`, Tabela 0). Tempo total: ~16 min num Mac com 10 núcleos; ~35–50 min em
máquinas mais lentas.

As predições do Random Forest podem variar na 4ª casa decimal entre sistemas operacionais
(Linux x86 vs. macOS ARM), por empates de ponto flutuante nas árvores profundas. Os demais
modelos reproduzem com diferença < 1e-6.

Flags:
- `--only base|ensemble|final|interp|robustez|vazamento`: roda só uma etapa. `final`, `interp`,
  `robustez` e `vazamento` exigem os resultados de `base` e `ensemble` (`results/preds/*.csv`,
  `results/best_params_*.json`) e falham com mensagem clara se faltarem.
- `--skip-gate`: pula o gate de sanidade (lento).

## Estrutura
| Arquivo | Conteúdo |
|---|---|
| `src/config.py` | seed, caminhos, colunas, custos ($C_{FP}=1$, $C_{FN}=5$) |
| `src/data.py` | download, limpeza, `results/sanity.txt` |
| `src/split.py` | divisão 60/20/20 estratificada, fixa em `data/splits.json` |
| `src/preprocess.py` | `make_preprocessor("linear"/"tree"/"ordinal")` (usar dentro de Pipeline) |
| `src/evaluate.py` | métricas e contrato de predições |
| `src/gate.py` | gate de sanidade do professor → `results/gate.txt` |
| `src/models_base.py` | Dummy, Logística, CART, MLP |
| `src/models_ensemble.py` | Random Forest, Gradient Boosting |
| `src/final_eval.py` | avaliação final no teste, calibração, limiar de Bayes |
| `src/interpret.py` | importâncias, dependência parcial, custo computacional |
| `src/robustez.py` | repetição em 5 outras divisões → `results/robustez.csv` |
| `src/vazamento.py` | efeito de incluir `duration` → `results/vazamento.csv` |
| `src/build_report.py` | gera `reports/relatorio.pdf` a partir de `reports/sections/*.md` |
| `reports/hipotese.md` | registro prévio de hipótese (commit `e929136`, antes dos ensembles) |

## Protocolo e contrato
- Hiperparâmetros: CV estratificado de 5 dobras **só no treino**. Validação: comparar modelos,
  calibrar, escolher limiar. Teste: usado **uma vez**, na avaliação final.
- Todo modelo chama `save_model_outputs(nome, pipeline, split)`, que grava
  `results/preds/{modelo}_{val|test}.csv` (`index`, `proba`). A Etapa 2 usa só esses arquivos.
- Pré-processamento sempre dentro de `Pipeline` (ajuste apenas no treino).
- Seed fixa: `config.SEED = 42`.
- Métrica principal: PR-AUC (11,7% de positivos). Custos: `C_FP=1`, `C_FN=5` (limiar de Bayes 1/6).

## Relatório
Texto em `reports/sections/*.md`; o PDF (`reports/relatorio.pdf`) é gerado com
`uv run --group report python src/build_report.py` (requer Google Chrome/Chromium no PATH).
Figuras em `results/figures/` (geradas pelos scripts de `src/`).
