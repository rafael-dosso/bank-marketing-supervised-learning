# 0. Repositório do projeto

O projeto com o código, os resultados, os dados, e as **instruções de execução** estão no repositório do GitHub a seguir: [https://github.com/rafael-dosso/bank-marketing-supervised-learning](https://github.com/rafael-dosso/bank-marketing-supervised-learning)

# 1. Contextualização do Problema, Checagem e Sanidade dos Dados

## 1.1 Contexto e formulação do problema

Os dados vêm de campanhas de telemarketing de um banco português (2008–2010), disponíveis no repositório UCI (*Bank Marketing*, id 222). Cada linha é um contato com um cliente, e o desfecho indica se ele **assinou um depósito a prazo**. A pergunta de pesquisa é: *com as informações disponíveis **antes** da ligação, é possível estimar a probabilidade de adesão de modo bem calibrado, e usar essa probabilidade para decidir a quem ligar sob custos assimétricos?*

Sejam $N = 45\,211$ contatos e $d = 16$ atributos. Denotamos a matriz de atributos por $\mathbf{X} \in \mathbb{R}^{N \times d}$ (com categóricas codificadas como descrito na Seção 3) e o alvo por $\mathbf{y} \in \{0,1\}^N$, em que $y_i = 1$ indica adesão. O objetivo é estimar $\eta(x) = \mathbb{P}(Y = 1 \mid X = x)$ e, a partir dela, uma regra de decisão $\hat{y}(x) \in \{0,1\}$.

**Custo de erro prático.** Ligar para quem não assina (falso positivo) custa $C_{FP}$; deixar de ligar para quem assinaria (falso negativo) custa $C_{FN}$. Adotamos $C_{FP} = 1$ e $C_{FN} = 5$ (a assinatura perdida pesa cinco vezes uma ligação inútil). O risco condicional de prever $1$ é $(1-\eta(x))\,C_{FP}$ e o de prever $0$ é $\eta(x)\,C_{FN}$; portanto a regra de Bayes prediz $1$ se e somente se

$$\eta(x) \;\ge\; t^\star = \frac{C_{FP}}{C_{FP} + C_{FN}} = \frac{1}{6} \approx 0{,}167,$$

em vez do limiar ingênuo de $0{,}5$. Essa regra é usada na Seção 5.

## 1.2 Variáveis e checagem de sanidade

Os 16 atributos usados são 7 numéricos (`age`, `balance`, `day`, `campaign`, `pdays`, `previous` e o indicador `prev_contacted`) e 9 categóricos (`job`, `marital`, `education`, `default`, `housing`, `loan`, `contact`, `month`, `poutcome`). A variável `duration` (duração da ligação) **foi removida**: ela só é conhecida *depois* da chamada e está fortemente ligada ao desfecho, portanto seu uso configuraria vazamento de dados (Seção 3).

| Verificação | Resultado |
|---|---|
| Volume amostral | $N = 45\,211$; $d = 16$ (≈ 50 colunas após *one-hot*) |
| Alvo | 11,70% positivos (5.289) vs. 88,30% negativos |
| Valores faltantes | nenhum nos dados brutos; `pdays` $= -1$ (nunca contatado, 81,7%) tratado como ausente + indicador `prev_contacted` |
| Categoria "unknown" | `poutcome` 81,7%, `contact` 28,8%, `education` 4,1%, `job` 0,6% |
| Anomalias | 3.766 clientes com `balance` < 0 (plausível: saldo devedor); 244 com `campaign` > 20 (cauda longa, máx. 63); 16 linhas duplicadas |

**Tratamento.** O valor "unknown" é mantido como uma categoria própria, pois sua presença pode ser informativa (por exemplo, `poutcome` desconhecido coincide com clientes nunca contatados antes). Em `pdays`, o código $-1$ não é uma quantidade: é convertido em ausente e imputado pela mediana do treino, com o indicador `prev_contacted` preservando a informação. As 16 duplicatas foram mantidas (0,04% dos dados, sem efeito material). A distribuição do alvo é **desbalanceada** (razão ≈ 1 : 7,5), o que exige amostragem estratificada e métricas sensíveis à classe rara.

**Gate de sanidade do enunciado.** A base atende $N \ge 1000$ e $d \ge 8$ e não é uma base de brinquedo. O baseline linear do gate (regressão logística $\ell_2$, $C = 1$, validação cruzada estratificada de 5 partes) obteve acurácia $0{,}893$, F1 ponderado $0{,}865$ e ROC-AUC $0{,}765$, todos $\le 0{,}92$: **aprovado**. O laudo completo está em `results/gate.txt`.

## 1.3 Métricas e linha de base

Como apenas 11,7% dos contatos convertem, a acurácia é enganosa: o classificador que sempre prediz "não" já acerta 88,3%. Adotamos como **métrica principal a PR-AUC** (área sob a curva precisão–revocação, estimada pela precisão média), que avalia o ranqueamento da classe rara, complementada por ROC-AUC, F1, escore de Brier e *log-loss*, estas duas últimas para qualidade probabilística (calibração). Na Seção 5, o desempenho decisório é medido pelo **custo esperado** sob a matriz $(C_{FP}, C_{FN})$.

**Baseline ingênuo.** Um estimador de prevalência constante, $\hat\eta(x) = \bar y_{\text{treino}}$ (`DummyClassifier(strategy="prior")`), tem PR-AUC igual à taxa de positivos ($\approx 0{,}117$) e ROC-AUC $= 0{,}5$. Qualquer modelo útil deve superar esses valores com folga.
