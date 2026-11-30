# 5. Resultados, Calibração, Teoria de Decisão e Trade-offs

A partir daqui o **conjunto de teste** (9.043 clientes, 1.058 positivos) é usado uma única vez, apenas para estimar o desempenho final. Escolhas de versão de probabilidade (bruta, Platt ou isotônica) e de limiar foram feitas na validação. Os intervalos de 95% vêm de 1.000 reamostras *bootstrap* do teste.

## 5.1 Desempenho no conjunto de teste

| Modelo | PR-AUC [IC 95%] | ROC-AUC [IC 95%] |
|---|---|---|
| Gradient Boosting | **0,462** [0,429; 0,495] | **0,806** [0,790; 0,821] |
| Random Forest | 0,460 [0,428; 0,494] | 0,800 [0,783; 0,815] |
| MLP | 0,435 [0,404; 0,470] | 0,791 [0,776; 0,807] |
| Logística | 0,412 [0,381; 0,448] | 0,773 [0,756; 0,789] |
| CART | 0,401 [0,370; 0,433] | 0,763 [0,745; 0,779] |
| Dummy | 0,117 [0,111; 0,123] | 0,500 |

*Tabela 3 — Métricas no teste com IC por bootstrap.*

A ordenação da validação se mantém, e os valores caem pouco (GBM: 0,473 → 0,462), o que indica que a seleção de modelo na validação não foi otimista. Os intervalos de modelos vizinhos se sobrepõem, mas isso não responde à pergunta relevante, porque os modelos são avaliados nas **mesmas** amostras. Por isso comparamos as diferenças pareadas:

| Comparação | Δ PR-AUC [IC 95%] | Δ ROC-AUC [IC 95%] |
|---|---|---|
| GBM − Logística | **+0,050** [+0,033; +0,065] | **+0,033** [+0,025; +0,042] |
| GBM − Random Forest | +0,002 [−0,009; +0,014] | +0,006 [−0,0001; +0,012] |

*Tabela 4 — Diferenças pareadas (mesmas reamostras bootstrap).*

O ganho do GBM sobre a logística é estatisticamente claro (o IC exclui zero em ambas as métricas e o GBM vence em 100% das reamostras). Já **GBM e Random Forest não se distinguem**: a diferença de PR-AUC (+0,002) é minúscula e seu IC contém zero. Em ROC-AUC, o limite inferior fica colado em zero (−0,0001); numa execução em macOS, em que o RF muda na quarta casa decimal, ele sai +0,0002. É um empate no limite, que não tratamos como vitória do GBM. A escolha do GBM como "campeão" é, portanto, uma convenção (menor Brier e log-loss, modelo muito mais leve — ver 5.4), e não uma vitória estatística.

**Robustez a outras divisões.** Todos os resultados acima vêm de uma única divisão (semente 42). Para verificar que a conclusão não depende dela, repetimos o treino e a avaliação em cinco outras divisões estratificadas 60/20/20 (sementes 1 a 5), **mantendo os hiperparâmetros** escolhidos na divisão original (sem nova busca).

| Modelo | PR-AUC média ± desvio (5 divisões) | Mín.–máx. |
|---|---|---|
| Gradient Boosting | 0,458 ± 0,012 | 0,441–0,474 |
| Random Forest | 0,450 ± 0,009 | 0,440–0,459 |
| Logística | 0,404 ± 0,013 | 0,391–0,427 |
| Δ GBM − Logística | **+0,054 ± 0,010** | +0,041 a +0,064 |
| Δ GBM − Random Forest | +0,008 ± 0,007 | −0,001 a +0,017 |

*Tabela 4b — Robustez a outras divisões (teste de cada divisão).*

O GBM supera a logística nas cinco divisões, com ganho médio de 0,054, próximo dos +0,050 da divisão original, e o desempenho do GBM (0,458) é consistente com os 0,462 da semente 42. Frente ao RF, o GBM fica à frente em quatro das cinco divisões, mas a diferença média (+0,008) é da ordem do desvio entre divisões (0,007), em linha com o empate estatístico da Tabela 4. Há uma ressalva: as divisões 1–5 reutilizam os hiperparâmetros escolhidos com dados que agora aparecem em seus conjuntos de teste, o que pode favorecer ligeiramente os modelos ajustados; como o efeito atinge todos os modelos igualmente, a comparação entre eles se mantém.

<div class="row"><img src="../results/figures/final_roc.png" alt="Curvas ROC no teste"><img src="../results/figures/final_pr.png" alt="Curvas precisão–revocação no teste"></div>

*Figura — Curvas ROC (esq.) e precisão–revocação (dir.) no teste. A linha pontilhada na curva PR é a prevalência (11,7%), que é o desempenho do classificador Dummy.*

## 5.2 Calibração e limiar de Bayes

**Calibração.** Um bom *ranking* não implica probabilidades confiáveis, e a decisão por custo exige probabilidades. Medimos o ECE (erro de calibração esperado) e, para cada modelo, escolhemos na validação entre a probabilidade bruta, Platt (sigmoide) e regressão isotônica.

| Modelo | ECE bruto (teste) | Versão escolhida (val.) | ECE após (teste) |
|---|---|---|---|
| GBM | 0,0154 | Platt | **0,0045** |
| Random Forest | 0,0103 | bruta | 0,0103 |
| MLP | 0,0310 | Platt | 0,0076 |
| Logística | 0,0164 | bruta | 0,0164 |
| CART | 0,0322 | isotônica | 0,0124 |

*Tabela 5 — ECE no teste, antes e depois da calibração escolhida na validação.*

As árvores profundas e o MLP são os mais descalibrados; o CART ganha muito (log-loss **no teste** de 0,395 → 0,297; o valor 0,587 da Tabela 1 é o da validação, antes da calibração) porque suas folhas só com negativos preveem probabilidade 0. O GBM melhora com Platt, e o RF já é razoavelmente calibrado (a média de muitas árvores suaviza as frequências das folhas). A logística, apesar de ser um modelo probabilístico, tem ECE de 0,016: a premissa de linearidade falha, e isso aparece também na calibração.

![Reliability diagram](../results/figures/final_calibracao.png)

**Limiar de Bayes.** Com custos $C_{FP} = 1$ (ligação desperdiçada) e $C_{FN} = 5$ (assinatura perdida), a decisão que minimiza o risco esperado é ligar quando $\hat p(x) \geq t^\star = C_{FP}/(C_{FP}+C_{FN}) = 1/6 \approx 0{,}167$. Comparamos três regras para o GBM calibrado, no teste:

| Regra | Limiar | FP | FN | Precisão | Revocação | Custo/cliente |
|---|---|---|---|---|---|---|
| Ingênua | 0,50 | 148 | 797 | 0,64 | 0,25 | 0,457 |
| **Bayes** | **0,167** | 830 | 454 | 0,42 | 0,57 | **0,343** |
| Empírica (val.) | 0,17 | 814 | 460 | 0,42 | 0,57 | 0,344 |
| Nunca ligar | — | 0 | 1.058 | — | 0 | 0,585 |
| Ligar para todos | — | 7.985 | 0 | 0,12 | 1 | 0,883 |

*Tabela 6 — Decisão e custo esperado no teste (GBM + Platt).*

Usar o limiar de Bayes reduz o custo em **25%** em relação a 0,5 e em 41% em relação a nunca ligar. O limiar *empírico*, escolhido minimizando o custo na validação, cai em 0,17 e o custo no teste é praticamente idêntico (0,344 contra 0,343): a teoria prevê o ponto ótimo sem precisar ajustá-lo, o que só é possível porque as probabilidades estão calibradas. O limiar 0,5 ignora a assimetria de custos e se torna ineficiente justamente por ser "natural". É também por isso que o F1 a 0,5 (≈ 0,33–0,41, Seção 4) subestimava a utilidade dos modelos.

![Custo esperado por limiar](../results/figures/final_custo_limiar.png)

**Sensibilidade a $C_{FN}$.** Variando $C_{FN}$ de 2 a 10, o limiar de Bayes se desloca (1/3, 1/4, 1/6, 1/11) e o limiar empírico da validação o acompanha (0,285; 0,245; 0,17; 0,11), com custos de teste quase iguais. A vantagem de usar o limiar de Bayes em vez de 0,5 cresce com a assimetria: com $C_{FN} = 10$ o custo é 0,54 contra 0,90 em 0,5. Esse resultado é estável diante de incerteza sobre a matriz de custos, que no negócio real é uma estimativa. Em todos os modelos o limiar de Bayes reduziu o custo entre 18% (CART) e 27% (RF) em relação a 0,5.

## 5.3 Interpretabilidade do modelo campeão
**MDI contra permutação (MDA).** A importância por impureza (MDI) do GBM coloca `month` (0,19), `pdays` (0,13), `poutcome` (0,11), `day` (0,10), `age` e `balance` (0,09 cada) nas primeiras posições. A permutação (queda de PR-AUC ao embaralhar o atributo na validação) dá outra leitura: `month` (0,072), `contact` (0,071) e `poutcome` (0,065) dominam, seguidos de `pdays` (0,039); `day` cai para 0,021, `age` para 0,014 e `balance` para 0,005. O MDI **superestima atributos contínuos de alta cardinalidade** (`day`, `age`, `balance`), que oferecem muitos pontos de corte e são frequentemente escolhidos para dividir nós mesmo quando só ajustam ruído; a permutação mede o efeito real sobre a predição fora da amostra de treino. As variáveis `job`, `education` e `default` têm importância por permutação próxima de zero. Para o RF o mesmo padrão aparece, com `poutcome` e `month` no topo.

![MDI vs MDA](../results/figures/interp_mdi_vs_mda.png)

**Dependência parcial.** O efeito de `month` é forte e não monotônico: a probabilidade média prevista é ≈ 0,28 em setembro, 0,26 em outubro e 0,25 em março, contra ≈ 0,11 em maio, janeiro, agosto e julho (próximo da prevalência). `contact = unknown` reduz a probabilidade pela metade (0,07 contra 0,14 em celular). Para `pdays`, a curva tem dois picos, perto de 90 e de 180 dias após um contato anterior, e depois fica plana — um padrão de limiares que o termo linear de uma logística não representa. O gráfico 2D de `poutcome` × `month` mostra que a probabilidade para quem teve sucesso anterior varia de 0,19 (maio) a 0,40 (setembro); é compatível com a interação prevista na hipótese, mas, como um PDP não distingue sozinho uma interação genuína de aditividade no logit, tratamos isso como indício e não como prova.

![Dependência parcial (GBM)](../results/figures/interp_pdp.png)

**Contraste com a logística.** O ordenamento da logística coincide com o do GBM para `month`, `contact`, `poutcome` e `housing`, mas há dois desencontros sistemáticos. (i) `pdays` e `age` têm coeficiente **zero** na logística L1 (que os eliminou), embora o GBM os classifique em 4º e 7º; relações não lineares não são capturadas por um termo linear. (ii) `job`, `loan`, `marital` e `education` aparecem relevantes pelos coeficientes (`job` em 4º), mas têm importância por permutação ≈ 0 no GBM; isso sugere que o efeito de `job` na logística absorve parte da variação de `month`/`contact`, que o GBM representa diretamente. Interpretar $\beta$ como importância exige cautela quando as variáveis são correlacionadas.

![Coeficientes da logística vs MDA do GBM](../results/figures/interp_coef_vs_mda.png)

## 5.4 Trade-offs práticos

| Modelo | Treino (s) | Latência 1 linha (ms, mediana) | 1.000 linhas (ms) | Tamanho do modelo |
|---|---|---|---|---|
| Logística | 3,5 | 7,5 | 9 | 4 KB |
| CART | 0,5 | 7,0 | 10 | 63 KB |
| MLP | 3,1 | 10,3 | 11 | 138 KB |
| Random Forest | 5,4 | **93** | 109 | **44,7 MB** |
| GBM | 1,4 | 7,3 | 27 | 1,7 MB |

*Tabela 7 — Custo computacional (ajuste final com os hiperparâmetros escolhidos).*

O GBM oferece o melhor desempenho com custo de inferência e tamanho semelhantes aos de modelos simples. Já o Random Forest, estatisticamente empatado com ele, é ≈ 13 vezes mais lento por requisição e ocupa ≈ 26 vezes mais memória, o que pesa na implantação. A latência de 1 linha dos modelos leves é dominada pelo pré-processamento do `Pipeline`, não pelo modelo. O custo da **busca de hiperparâmetros** foi bem maior que o do ajuste final: a regressão logística com `saga` e 11×2 combinações levou ≈ 870 s, mais do que a busca do MLP (≈ 150 s) e a do CART (≈ 60 s). Em termos de interpretabilidade, a logística oferece coeficientes diretos, mas ao custo de 0,05 de PR-AUC; no GBM recuperamos a interpretação por MDA e PDP, que é global e aproximada.
