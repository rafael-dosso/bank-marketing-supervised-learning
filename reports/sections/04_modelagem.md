# 4. Modelagem, Teste de Ensembles e Decomposição de Erro

As tabelas desta seção usam a **validação**; as curvas de validação e de sensibilidade usam CV de 5 dobras dentro do treino. O teste só aparece na Seção 5.

## 4.1 Modelos base
A Tabela 1 resume o desempenho dos seis modelos na validação (PR-AUC é a métrica principal; a prevalência de 11,7% é o valor de um classificador sem informação).

| Modelo | PR-AUC | ROC-AUC | Brier | Log-loss |
|---|---|---|---|---|
| Dummy (prevalência) | 0,117 | 0,500 | 0,103 | 0,361 |
| Logística | 0,414 | 0,771 | 0,085 | 0,298 |
| CART | 0,426 | 0,779 | 0,084 | 0,587 |
| MLP | 0,457 | 0,793 | 0,082 | 0,291 |
| Random Forest | 0,470 | 0,803 | 0,080 | 0,281 |
| Gradient Boosting | **0,473** | **0,806** | **0,080** | **0,280** |

*Tabela 1 — Métricas na validação (limiar-independentes; F1, precisão e revocação a 0,5 ficam para a Seção 5, onde o limiar é discutido).*

**Regressão logística.** A curva de validação em $C$ (figura abaixo) é plana a partir de $C \approx 0{,}1$ e a curva de treino coincide com a de validação cruzada: não há distância entre elas, ou seja, **não há sobreajuste**; o desempenho baixo para $C$ pequeno é subajuste por excesso de regularização. O platô em ≈ 0,40 indica que o limite é a forma aditiva-linear no logit — **viés alto**, como previsto na Seção 2.

![Logística: curva de validação em C](../results/figures/base_logistic_validacao.png)

**CART.** A curva de validação em profundidade mostra o clássico sobreajuste: a PR-AUC de treino sobe de 0,21 (profundidade 1) até 0,97 (profundidade 30), enquanto a de validação cruzada atinge o máximo (≈ 0,30 nessa varredura) em profundidade ≈ 12 e **cai** para 0,19 com profundidade 30. A árvore profunda memoriza ruído (alta variância). A regularização por folha mínima grande (50 amostras) é o que a torna competitiva (0,391 em CV; 0,426 na validação), e reduz a distância treino–CV para ≈ 0,08. Mesmo assim, o log-loss de 0,587 mostra que ainda há folhas só com negativos: elas preveem probabilidade 0, e cada positivo que cai nelas pesa muito no log-loss.

![CART: curva de validação em profundidade](../results/figures/base_cart_validacao.png)

**MLP.** A arquitetura (64, 32) com $\alpha$ pequeno atinge 0,457 na validação, acima da logística e da árvore, mas abaixo dos ensembles. A curva em $\alpha$ mostra distância treino–CV de ≈ 0,06 (0,47 contra 0,41), sobreajuste moderado; com $\alpha = 10$, o maior valor testado, há subajuste (PR-AUC ≈ 0,27). O MLP tem a maior revocação a 0,5 entre os modelos (0,31).

![MLP: curva de validação em alpha](../results/figures/base_mlp_validacao.png)

## 4.2 Ensembles e decomposição viés-variância
**Random Forest e Gradient Boosting** superam todos os modelos base. A PR-AUC de validação passa de 0,414 (logística) para 0,473 (GBM), ganho de **+0,058**, e de 0,426 (CART) para 0,470 (RF), **+0,044**. O GBM e o RF estão praticamente empatados (0,4727 contra 0,4702); sem intervalo de confiança não se pode afirmar que um é melhor que o outro, e essa comparação é refeita com *bootstrap* pareado na Seção 5.

**Sensibilidade a $M$ e $\eta$.** As curvas abaixo são PR-AUC de CV no treino, não da validação. No RF, o ganho com o número de árvores $M$ satura rápido (≈ 0,43 a partir de 100 árvores) e não volta a cair: é o esperado para bagging, cuja variância cai com $1/M$ até o piso $\rho\sigma^2$, e que **não sobreajusta ao aumentar $M$**. No GBM, a taxa de aprendizado importa: com $M$ escolhido por parada antecipada, o ótimo está em $\eta \approx 0{,}01$–$0{,}02$ (≈ 0,434) e o desempenho **cai** para $\eta$ grande (0,411 em $\eta = 0{,}3$), pois passos largos fazem o boosting ajustar ruído; $\eta$ muito pequeno (0,005) também perde um pouco, por limite no número de árvores. Com $\eta$ fixo, o GBM atinge o máximo perto de 600 árvores e depois piora devagar (curva em `results/figures/ens_gbm_vs_M.png`), ao contrário do RF.

<div class="row"><img src="../results/figures/ens_rf_vs_M.png" alt="RF: PR-AUC vs M"><img src="../results/figures/ens_gbm_vs_eta.png" alt="GBM: PR-AUC vs taxa de aprendizado"></div>

**Sensibilidade à profundidade.** Aqui os dois métodos se comportam de forma oposta. No RF, a PR-AUC sobe de 0,35 (profundidade 2) até ≈ 0,43 em profundidade 12–16 e fica estável daí em diante, mesmo com árvores sem limite: a média absorve a variância das árvores profundas, então vale a pena usá-las. No GBM, medido pelo número de folhas por árvore, há um ótimo claro em 31 folhas (0,434). Com 3 folhas o modelo fica preso no viés (0,402); com 63 e 127 folhas a PR-AUC volta a cair (0,431 e 0,426), porque cada árvore já ajusta ruído e a soma acumula esse erro.

<div class="row"><img src="../results/figures/ens_rf_vs_depth.png" alt="RF: PR-AUC vs profundidade"><img src="../results/figures/ens_gbm_vs_depth.png" alt="GBM: PR-AUC vs número de folhas"></div>

**Decomposição empírica.** Reamostrando o treino 25 vezes por *bootstrap*, treinamos cada modelo e medimos, sobre a validação, a variância das probabilidades previstas entre as réplicas e o viés², que é o erro quadrático da previsão média contra os rótulos observados. Como os rótulos são 0 ou 1, esse viés² já inclui o ruído irredutível, e o Brier médio das réplicas é exatamente viés² + variância.

| Modelo | Viés² | Variância | Brier total |
|---|---|---|---|
| CART (profundidade livre) | 0,0877 | **0,0836** | 0,1713 |
| Logística ($C = 1$) | 0,0850 | 0,0002 | 0,0852 |
| Random Forest | 0,0801 | 0,0012 | 0,0813 |
| Gradient Boosting | 0,0803 | 0,0006 | 0,0808 |

*Tabela 2 — Decomposição viés–variância (25 réplicas bootstrap).*

**Ressalva metodológica:** a decomposição usa modelos de referência com hiperparâmetros simples e fixos (CART de profundidade livre e logística com $C=1$), e não as versões selecionadas por validação cruzada. Para o CART isso é deliberado, pois o objetivo é medir a variância de uma árvore profunda sem regularização; já a logística de $C = 1$ difere pouco da escolhida ($C = 0{,}1$, ver curva de validação: o PR-AUC varia 0,002 nessa faixa). Os números devem ser lidos como comparação entre famílias, não como propriedade dos modelos finais.

A leitura é nítida. A **árvore profunda** tem variância 0,084, mais de 70 vezes a do RF (0,0012): o bagging, ao fazer a média de árvores descorrelacionadas, remove praticamente toda a variância, o que é compatível com $\mathrm{Var}(\bar f) = \rho\sigma^2 + \frac{1-\rho}{M}\sigma^2$ com $\rho$ pequeno. O viés² também cai um pouco (0,0877 → 0,0801), em parte porque as árvores do RF são levemente regularizadas (profundidade 20, folha mínima 5). A **logística** tem variância desprezível (0,0002), mas o viés² de 0,0850 é o maior entre os modelos além do CART; o GBM reduz o viés² para 0,0803 (−5,6%). Como o viés² inclui o ruído irredutível, a maior parte dos ≈ 0,08 comum a todos os modelos é ruído que nenhum modelo remove, e por isso as diferenças absolutas entre ensembles e logística são pequenas. A margem restante (≈ 0,005 de viés²) corresponde ao ganho de aproximação que as interações capturam.

Um resultado não segue o roteiro do livro-texto: o RF tem viés² ligeiramente **menor** que o GBM (0,0801 contra 0,0803), e o GBM só fica à frente no Brier total porque tem **menos variância** (0,0006 contra 0,0012). Os dois chegam ao mesmo lugar por caminhos diferentes. O RF parte de árvores profundas, que têm viés baixo, e corta a variância com a média. O GBM parte de árvores pequenas, que têm viés alto, e corta o viés somando árvores em sequência; a taxa de aprendizado baixa (0,01) e a subamostragem seguram a variância. A diferença final entre eles (0,0005 de Brier) é pequena demais para apontar um vencedor, o que combina com o empate em PR-AUC.

![Decomposição viés-variância](../results/figures/ens_bias_variance.png)

**Confronto com a hipótese registrada (Seção 2).** As previsões e os critérios de falseamento foram registrados antes de rodar os ensembles. Os resultados vêm da validação; os intervalos de confiança, do teste (Seção 5).

| Previsão ou critério | Resultado | Estado |
|---|---|---|
| GBM supera a logística em ≥ 0,04 PR-AUC | +0,058 (validação); +0,050 [0,033; 0,065] (teste) | confirmada no valor pontual; o limite inferior do IC fica abaixo de 0,04 |
| RF supera o CART, com ganho menor que o do GBM sobre a logística | +0,044 contra +0,058 | confirmada |
| Variância do CART ≫ RF; viés² logística > GBM | 0,084 ≫ 0,0012; 0,0850 > 0,0803 | confirmada |
| (i) Logística dentro do IC do GBM | 0,412 fora de [0,429; 0,495] (teste) | **não** ocorreu |
| (ii) GBM abaixo do RF | 0,4727 contra 0,4702 | **não** ocorreu, mas a diferença é ínfima |
| (iii) Variância do RF não menor que a do CART | 0,0012 contra 0,084 | **não** ocorreu |

O GBM ficou acima do RF por apenas 0,0026 na validação, de modo que o critério (ii) não foi acionado. Mas a vantagem não é distinguível de zero: no teste, a diferença pareada é +0,002 com IC [−0,009; +0,014] (Seção 5), ou seja, os dois ensembles empatam.
