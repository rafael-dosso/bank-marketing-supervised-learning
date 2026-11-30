# 7. Referências e Declaração de Uso de Ferramentas

**Dados.** Moro, S., Rita, P., Cortez, P. *Bank Marketing* (UCI Machine Learning Repository, id 222). Moro, S., Cortez, P., Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems*, 62, 22–31.

**Bibliotecas abertas.**
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830 (regressão logística, CART, MLP, Random Forest, validação cruzada, métricas, calibração, importância por permutação, dependência parcial).
- Ke, G. et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS*.
- Harris, C. R. et al. (2020). Array programming with NumPy. *Nature*, 585. McKinney, W. (2010). Data structures for statistical computing in Python (pandas). Virtanen, P. et al. (2020). SciPy 1.0. *Nature Methods*, 17. Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering*, 9(3).
- Ambiente e dependências: `uv` (Astral). Geração deste relatório: `markdown-it-py`, `latex2mathml` e Chromium (impressão em PDF).

**Referências teóricas.** Breiman, L. (1996). Bagging predictors. *Machine Learning*, 24. Breiman, L. (2001). Random forests. *Machine Learning*, 45. Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. *Annals of Statistics*, 29. Hastie, T., Tibshirani, R., Friedman, J. (2009). *The Elements of Statistical Learning*, 2ª ed. Platt, J. (1999). Probabilistic outputs for support vector machines. Niculescu-Mizil, A., Caruana, R. (2005). Predicting good probabilities with supervised learning. *ICML*. Elkan, C. (2001). The foundations of cost-sensitive learning. *IJCAI*. Saito, T., Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot on imbalanced datasets. *PLoS ONE*, 10(3).

**Ferramentas de assistência.** Utilizamos o Claude Code (Anthropic) como assistente de programação e de redação: apoio na escrita e depuração do código em `src/`, na geração de rascunhos de texto e na conferência de números. O desenho experimental (hipótese registrada previamente, protocolo, custos, escolha do conjunto de dados e dos modelos) e a interpretação dos resultados são de autoria dos integrantes, que respondem pelo conteúdo. Todo o código e os resultados são reproduzíveis a partir do repositório com semente fixa.
