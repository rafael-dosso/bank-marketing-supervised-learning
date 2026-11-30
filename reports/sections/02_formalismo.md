# 2. Formalismo Teórico e Premissas dos Modelos

Comparamos três famílias de modelos individuais — **regressão logística regularizada**, **árvore CART** e **rede neural MLP** — e dois ensembles de árvores, **Random Forest** (bagging) e **Gradient Boosting**.

## 2.1 Hipóteses de cada família

### Regressão logística regularizada (GLM)
Assume $Y \mid X = x \sim \text{Bernoulli}\big(\sigma(\beta^\top x)\big)$ com $\sigma(z) = 1/(1+e^{-z})$, isto é, o **log-odds é linear e aditivo** nos atributos, sem interações. Os coeficientes minimizam a log-verossimilhança negativa penalizada

$$\hat\beta = \mathrm{argmin}_{\beta} \; -\sum_{i=1}^N \big[y_i \log\sigma(\beta^\top x_i) + (1-y_i)\log(1-\sigma(\beta^\top x_i))\big] + \lambda\,\Omega(\beta).$$

A regularização tem leitura bayesiana: $\Omega(\beta) = \tfrac12\|\beta\|_2^2$ (Ridge) equivale à estimação MAP com *priori* Gaussiana $\beta_j \sim \mathcal{N}(0, \tau^2)$, enquanto $\Omega(\beta) = \|\beta\|_1$ (Lasso) equivale a uma *priori* de Laplace, que induz esparsidade. O modelo fornece probabilidades diretamente da verossimilhança e tende a ser bem calibrado se a premissa de linearidade vale.

### Árvore de decisão CART
Não faz hipótese paramétrica sobre $Y \mid X$: aproxima $\eta(x)$ por uma função **constante por partes** sobre uma partição do espaço em retângulos ortogonais, $\hat\eta(x) = \sum_m c_m \mathbf{1}\{x \in R_m\}$. Os cortes são escolhidos de forma gulosa minimizando a impureza (Gini ou entropia, esta última equivalente a maximizar a verossimilhança de perfil de uma Bernoulli por folha). Captura **interações e não linearidades** naturalmente, mas é um estimador **instável**: pequenas mudanças na amostra alteram a partição, o que se traduz em alta variância quando a árvore é profunda.

### Rede neural MLP
Modelo $\eta(x) = \sigma\big(w_L^\top h_{L-1}(\cdots h_1(x))\big)$, com $h_\ell = \phi(W_\ell h_{\ell-1} + b_\ell)$ e $\phi$ não linear (ReLU). Mantém a verossimilhança Bernoulli (perda de entropia cruzada), mas com um preditor linear *aprendido* sobre representações não lineares, o que lhe permite aproximar fronteiras complexas. A regularização $\ell_2$ ($\alpha$) e a parada antecipada controlam a variância. Sua função de perda é não convexa e o resultado depende da inicialização; exige atributos padronizados.

### Ensembles
**Random Forest**: média de $M$ árvores treinadas em amostras *bootstrap* com sorteio aleatório de atributos a cada corte. Se as árvores têm variância $\sigma^2$ e correlação par a par $\rho$, a variância da média é $\rho\,\sigma^2 + \frac{1-\rho}{M}\sigma^2$: o bootstrap e o sorteio de atributos reduzem $\rho$, e com $M$ grande o segundo termo fica desprezível. O **viés praticamente não muda** — o método ataca a variância. **Gradient Boosting**: modelo aditivo $F_M(x) = F_0 + \sum_{m=1}^M \eta\, h_m(x)$ construído por descida de gradiente no espaço de funções, ajustando cada árvore pequena $h_m$ ao gradiente negativo da perda (resíduos) da etapa anterior. Reduz o **viés** por aproximação sucessiva; a taxa de aprendizado $\eta$, a profundidade e $M$ controlam o equilíbrio e o risco de ajustar ruído.

*Notação:* seguimos o enunciado e o LightGBM e chamamos a taxa de aprendizado de $\eta$ (nas aulas, $\nu$). Não confundir com $\eta(x) = \mathbb{P}(Y = 1 \mid X = x)$ da Seção 1; o contexto deixa claro qual dos dois está em uso.

## 2.2 Adequação ao problema

- **Linearidade aditiva.** É pouco plausível. O efeito de `poutcome` (sucesso em campanha anterior) tende a depender de `month` e `contact`, e `balance`, `age` e `previous` devem ter efeitos de patamar e não monotônicos (a adesão sobe para jovens e idosos). Isso fere a premissa da logística.
- **Escalas e colinearidade.** `balance` (de $-8019$ a $102\,127$) e `pdays` têm escalas muito diferentes de `day` ou `previous`, o que obriga a padronizar os dados para a logística e o MLP (as árvores são invariantes a ela). `pdays` e `prev_contacted` são redundantes por construção, uma colinearidade branda que a regularização tolera.
- **Categóricas.** `job` e `month` têm cardinalidade moderada (12 níveis); após o *one-hot* aparecem colunas esparsas, o que favorece modelos regularizados e árvores.
- **Desbalanceamento (11,7%).** Com tão poucos positivos, uma árvore profunda gera muitas folhas só com negativos, que preveem probabilidade 0. Essas probabilidades extremas são pouco confiáveis e prejudicam a calibração.

**Modelo mais adequado a priori:** ensembles de árvores, em especial o Gradient Boosting, porque a fronteira de Bayes parece ter interações de ordem baixa a média e há mistura de variáveis numéricas assimétricas e categóricas — um terreno em que somas de árvores dispensam transformações manuais. O MLP deve ficar entre a logística e os ensembles.

## 2.3 Registro prévio de hipótese e critério de falseamento

O registro completo, **anterior a qualquer execução de ensemble**, está em `reports/hipotese.md`. Em síntese:

- **Decomposição do erro:** os modelos lineares são dominados por **viés de aproximação** (interações ausentes); o CART profundo, por **variância** amostral.
- **Previsão observável:** o Gradient Boosting supera a logística em pelo menos $0{,}04$ de PR-AUC na validação; o Random Forest supera o CART individual, com ganho menor que o do boosting sobre a logística. Na decomposição empírica, a variância do CART é muito maior que a do RF, e o viés² da logística é maior que o do GBM.
- **Critério de falseamento:** a hipótese é refutada se (i) a logística ficar dentro do intervalo de confiança do GBM (fronteira essencialmente linear); (ii) o GBM ficar abaixo do RF (amplificação de ruído no boosting); ou (iii) a variância do RF não for menor que a do CART.
