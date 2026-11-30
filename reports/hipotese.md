# Registro prévio de hipótese (Seção 2)

> Registrado em 2026-11-29, **antes** de rodar qualquer ensemble (RF/GBM) e antes de ver
> qualquer métrica dos modelos individuais. Não editar depois de ver os resultados; a data do
> commit é a prova do registro prévio.

## 1. Hipótese de decomposição do erro
O problema é dominado, para os modelos lineares, por **viés de aproximação**: a probabilidade de
assinatura deve depender de **interações** entre `poutcome`, `month` e `contact` (por exemplo, o
efeito de ter sucesso em campanha anterior muda conforme o mês e o canal) e de efeitos de
patamar em `pdays`/`previous`/`balance`. A logística (aditiva no logit, linear nos atributos)
não representa essas interações. Já a **árvore CART profunda** captura interações mas sofre
de **alta variância**: com 11,7% de positivos e categóricas de cardinalidade moderada
(`job`, `month`), folhas pequenas se ajustam a ruído e a predição muda muito entre amostras.

- Modelo que mais se adequa a priori às premissas: modelos de árvores combinadas
  (Gradient Boosting / Random Forest), porque a fronteira de Bayes é plausivelmente
  não linear e com interações de ordem baixa a média.
- O MLP deve ficar entre a logística e os ensembles: captura não linearidades, mas com
  pouca estrutura indutiva para categóricas esparsas e ruído considerável.

## 2. Previsão observável
- **Gradient Boosting** apresenta o maior ganho: supera a logística em **≥ 0,04 de PR-AUC** na
  validação (redução de viés por aproximação sucessiva no espaço de funções).
- **Random Forest** supera o CART individual (redução de variância por bootstrap e
  descorrelação via sorteio de atributos), com ganho menor que o do GBM sobre a logística.
- Na decomposição empírica (reamostragens bootstrap do treino): variância do CART >> variância
  do RF; viés² da logística > viés² do GBM.

## 3. Critério de falseamento
A hipótese é **refutada** se qualquer um ocorrer (comparando intervalos por bootstrap):
- a logística ficar **dentro do IC** do GBM (fronteira de Bayes essencialmente linear nos
  atributos observados, ou limite imposto pelo ruído irredutível);
- o GBM ficar **abaixo do RF** (indício de amplificação de ruído no boosting);
- a variância empírica do RF **não for menor** que a do CART.

Data do registro: 2026-11-29.
