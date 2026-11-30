# 3. Protocolo Experimental e Validação Estatística

Os dados (N = 45.211) foram divididos **uma única vez** em treino (60%), validação (20%) e teste (20%), de forma **estratificada** pela variável-alvo e com semente fixa (`SEED = 42`). A estratificação é necessária porque apenas 11,7% dos clientes assinam o depósito: sem ela, a taxa de positivos oscilaria entre as partições e as métricas ficariam instáveis. Os índices ficam congelados em `data/splits.json`, de modo que todos os modelos veem exatamente as mesmas partições.

Cada partição tem um papel distinto: o **treino** ajusta parâmetros e hiperparâmetros (via validação cruzada interna); a **validação** compara modelos, ajusta a calibração e escolhe o limiar de decisão; o **teste** é tocado uma única vez, na avaliação final (Seção 5). Uma limitação deve ser registrada: as linhas do `bank-full` são cronológicas (2008–2010), mas a base não traz data; a divisão aleatória ignora, portanto, a deriva temporal e tende a ser otimista em relação a um uso real, em que se prevê o futuro com dados do passado.

## 3.1 Garantia contra vazamento de dados
Há duas fontes de vazamento tratadas explicitamente.

**(1) Vazamento de atributo.** A variável `duration` (duração da ligação) só é conhecida *depois* do contato e determina quase deterministicamente o desfecho. Ela foi **removida**: mantê-la elevaria a ROC-AUC acima de 0,9, mas o modelo seria inútil para decidir *a quem ligar*. Para quantificar o que está em jogo, treinamos os mesmos modelos (com os hiperparâmetros escolhidos) **com** `duration` e comparamos na validação (Tabela 0): a ROC-AUC da logística sobe de 0,771 para 0,912 e a do GBM de 0,806 para 0,938; a PR-AUC do GBM passa de 0,473 para 0,643. A `duration` sozinha, sem nenhum outro atributo, já produz ROC-AUC de 0,802, ou seja, o mesmo nível do GBM completo sem ela. Esse ganho é artificial: a duração só existe depois que o cliente atendeu e conversou, momento em que a decisão de ligar já foi tomada.

| Modelo | ROC-AUC sem `duration` | ROC-AUC com `duration` | PR-AUC sem | PR-AUC com |
|---|---|---|---|---|
| Logística | 0,771 | 0,912 | 0,414 | 0,556 |
| GBM | 0,806 | 0,938 | 0,473 | 0,643 |

*Tabela 0 — Efeito de incluir `duration` (validação).*

**(2) Vazamento de pré-processamento.** Imputação, padronização e codificação *one-hot* (ou ordinal, para o LightGBM) ficam **dentro de um `Pipeline`** e são ajustadas só com o treino de cada dobra. Assim, estatísticas da dobra de validação ou do teste nunca influenciam a transformação. A única transformação feita antes da divisão é determinística e não usa estatística nenhuma: criamos `prev_contacted` a partir de `pdays = -1`, que apenas recodifica a ausência de contato anterior.

O conjunto de teste (`X_test`, `y_test`) é acessado apenas pela função que grava as probabilidades de cada modelo (`save_model_outputs`); nenhuma escolha de hiperparâmetro, limiar ou modelo usa o teste.

## 3.2 Otimização de hiperparâmetros
Os hiperparâmetros são escolhidos por **validação cruzada estratificada de 5 dobras aplicada somente ao treino**, com `scoring = "average_precision"` (PR-AUC). Escolhemos a PR-AUC como métrica de seleção porque, com 11,7% de positivos, ela reflete a qualidade do *ranking* na região que interessa (a cauda dos clientes mais prováveis) e não é inflada pela classe negativa majoritária, como a acurácia (a linha de base trivial já acerta 88,3%). Nos modelos base, o desvio-padrão entre dobras fica em ≈ 0,012–0,016 (para os ensembles ele não foi registrado), de modo que diferenças menores que isso não são informativas.

| Modelo | Espaço de busca | Melhor configuração | PR-AUC (CV) |
|---|---|---|---|
| Logística | $C \in 10^{[-3,2]}$ (11 valores) × {L1, L2}, solver `saga` | $C = 0{,}1$, L1 | 0,401 ± 0,016 |
| CART | `max_depth`, `min_samples_leaf` ∈ {1, 5, 20, 50}, `ccp_alpha` | `min_samples_leaf = 50`, sem poda | 0,391 ± 0,016 |
| MLP | camadas {(32), (64,32)}, $\alpha$, taxa de aprendizado; busca aleatória | (64, 32), $\alpha \approx 5\times10^{-5}$ | 0,407 ± 0,012 |
| Random Forest | $M$, profundidade, `max_features`, `min_samples_leaf` | $M = 300$, prof. 20, `max_features = 0,3`, folha 5 | 0,433 |
| Gradient Boosting | $\eta$, folhas, `min_child_samples`, subamostragem | $\eta = 0{,}01$, 31 folhas, ≈ 500 árvores | 0,434 |

*Espaço de busca e melhor configuração de cada modelo (PR-AUC média na CV do treino).*

Na regressão logística a penalização L1 foi preferida à L2, mas a diferença de PR-AUC entre $C = 0{,}1$ e $C = 100$ é de apenas 0,002: o modelo é pouco sensível à regularização quando $C$ não é muito pequeno, o que já indica que seu limite é de **viés** (forma funcional) e não de variância. Para o GBM o número de árvores foi escolhido por *early stopping* dentro de cada dobra (entre 269 e 896 árvores), o que evita usar a validação final para decidir o critério de parada. O modelo final usa a mediana desses valores mais 10% (502 árvores), porque é treinado com o treino inteiro, cerca de 25% maior que o de cada dobra.
