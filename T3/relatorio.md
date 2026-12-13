# GCC1734 – Inteligência Artificial
## Trabalho 3 – Aprendizado de Máquina

**Matrícula:** 2220242BCC  
**Cálculo do dataset:** `2220242 mod 4 + 1 = 3` → **Diabetes Dataset (Regressão)**  
**Professor:** Eduardo Bezerra — CEFET/RJ  

---

## 1. Descrição do Conjunto de Dados

O **Diabetes Dataset** (`sklearn.datasets.load_diabetes`) contém medidas clínicas de **442 pacientes** diabéticos. A tarefa é de **regressão supervisionada**: prever um valor numérico contínuo que representa a **progressão da doença um ano após a coleta das medidas de base**.

| Propriedade | Valor |
|---|---|
| Número de amostras | 442 |
| Número de features | 10 |
| Tipo de tarefa | Regressão |
| Alvo (range) | 25 a 346 (contínuo) |
| Alvo (média ± std) | 152,1 ± 77,1 |

**Variáveis de entrada:**

| Feature | Descrição |
|---|---|
| `age` | Idade |
| `sex` | Sexo |
| `bmi` | Índice de massa corporal |
| `bp` | Pressão arterial média |
| `s1` | Colesterol total |
| `s2` | LDL |
| `s3` | HDL |
| `s4` | Razão colesterol / HDL |
| `s5` | Log de triglicerídeos séricos |
| `s6` | Glicose no sangue |

**Variável-alvo:** valor contínuo de progressão da doença (escala 25–346).

![Distribuição do alvo e correlações com as features](fig_3_1_preparacao.png)

---

## 2. Metodologia Experimental

### 2.1 Divisão dos Dados

Os dados foram divididos em três partições mutuamente exclusivas com `random_state=42`:

| Partição | Amostras | Proporção |
|---|---|---|
| Treino | 308 | ~70% |
| Validação | 67 | ~15% |
| Teste | 67 | ~15% |

A divisão foi feita em dois `train_test_split` sequenciais: o primeiro isola o teste (15%); o segundo divide o restante em treino e validação. O conjunto de teste foi utilizado **uma única vez**, ao final, após a escolha definitiva do modelo garantindo uma estimativa honesta de generalização.

### 2.2 Pré-processamento

Foi aplicado `StandardScaler` (z-score: média 0, desvio 1). O `.fit()` foi realizado **exclusivamente no treino**; validação e teste receberam apenas `.transform()`, impedindo que informações desses conjuntos contaminem a normalização.

### 2.3 Modelos Treinados

| Seção | Modelo | Observação |
|---|---|---|
| 3.2 | Ridge Regression (α=1.0) | Baseline linear |
| 3.3 | Decision Tree Regressor | Sem restrição de profundidade |
| 3.3 | Random Forest Regressor | 100 árvores |
| 3.4 | Random Forest + ajuste de `max_depth` | Hiperparâmetro variado: {2, 3, 5, 8, 12, None} |

### 2.4 Métricas

Para regressão foram utilizadas MSE, RMSE e MAE. O RMSE é a métrica principal por estar na mesma unidade do alvo, facilitando interpretação. O MAE é mais robusto a outliers.

### 2.5 Aprendizado Não Supervisionado

Foi aplicado **PCA** para reduzir as 10 features a 2 dimensões e visualizar a estrutura dos dados sem uso dos rótulos.

---

## 3. Resultados

### 3.1 Modelo Linear — Ridge Regression

| Conjunto | MSE | RMSE | MAE |
|---|---|---|---|
| Treino | 2892,292 | 53,780 | 44,077 |
| Validação | 2603,686 | **51,026** | **40,507** |

RMSE de treino e validação muito próximos indicam **ajuste razoável**, sem sinais de overfitting ou underfitting severo. O Ridge serviu como um forte baseline: seus coeficientes são diretamente interpretáveis e a regularização L2 lida bem com a multicolinearidade entre as variáveis lipídicas (`s1`–`s6`).

![Ridge — Real vs. Predito e coeficientes](fig_3_2_ridge.png)

---

### 3.2 Modelos Não Lineares e Ensemble

| Modelo | MSE (val) | RMSE (val) | MAE (val) |
|---|---|---|---|
| Ridge | 2603,686 | **51,026** | **40,507** |
| Decision Tree | 7247,642 | 85,133 | 64,806 |
| Random Forest (sem restrição) | 3931,038 | 62,698 | 52,293 |

A **Decision Tree sem restrição** apresentou RMSE de treino = 0 e RMSE de validação = 85,1 — overfitting severo, pois sem `max_depth` a árvore memoriza cada amostra do treino. A **Random Forest** reduziu esse problema via bagging (RMSE val = 62,7), mas ainda ficou abaixo do Ridge neste dataset de tamanho moderado.

![Comparação de modelos e importância de features](fig_3_3_modelos.png)

---

### 3.3 Ajuste de Hiperparâmetros — Random Forest (`max_depth`)

| max_depth | RMSE Treino | RMSE Validação | MAE Validação |
|---|---|---|---|
| 2 | 54,014 | 59,070 | 47,148 |
| **3** ★ | **49,276** | **58,729** | **46,817** |
| 5 | 37,889 | 59,041 | 48,237 |
| 8 | 25,467 | 61,193 | 50,712 |
| 12 | 21,535 | 63,197 | 52,456 |
| None | 21,401 | 62,698 | 52,293 |

`max_depth=3` obteve o menor RMSE de validação (58,729). A partir de depth=5, o RMSE de treino cai mas o de validação sobe — padrão clássico de overfitting crescente.

**Avaliação final no conjunto de teste** (modelo com `max_depth=3`, executada uma única vez):

| Métrica | Validação | Teste |
|---|---|---|
| RMSE | 58,729 | 56,616 |
| MAE | 46,817 | 45,749 |

![Curva de validação — max_depth](fig_3_4_hiperparametros.png)

---

### 3.4 PCA — Aprendizado Não Supervisionado

| Componente | Variância Explicada | Acumulada |
|---|---|---|
| PC1 | 40,2% | 40,2% |
| PC2 | 14,9% | 55,2% |

As duas primeiras componentes capturam 55,2% da variância total. Na projeção 2D, é possível observar uma tendência ao longo de PC1: amostras com progressão mais baixa tendem a se concentrar em uma extremidade e as com progressão mais alta na outra — coerente com o fato de PC1 ser dominado por `bmi`, `s5` e `s4`, as features mais correlacionadas com o alvo. A separação não é nítida pois o alvo é contínuo e 44,8% da variância foi descartada.

![PCA — Projeção 2D e loadings](fig_3_5_pca.png)

![Variância acumulada por componente](fig_3_5_pca_variancia.png)

---

## 4. Síntese Final

**Qual modelo teve melhor desempenho de validação?**  
O **Ridge Regression** (RMSE = 51,0) foi o melhor modelo geral, superando inclusive a Random Forest ajustada (RMSE = 58,7). Isso é esperado em datasets pequenos: modelos mais complexos precisam de mais dados para explorar sua capacidade sem overfitting.

**Qual modelo foi mais simples de interpretar?**  
O **Ridge Regression**: cada coeficiente expressa diretamente o peso linear de uma feature padronizada. `s5` e `bmi` são os preditores positivos mais fortes; `s1` tem coeficiente negativo como artefato de multicolinearidade com os demais indicadores lipídicos.

**Houve sinais de underfitting ou overfitting?**

| Modelo | Diagnóstico |
|---|---|
| Ridge | Ajuste razoável — RMSE treino ≈ RMSE validação |
| Decision Tree | Overfitting severo — RMSE treino = 0, val = 85,1 |
| Random Forest (sem restrição) | Overfitting moderado — treino = 21,4, val = 62,7 |
| Random Forest (max_depth=3) | Equilibrado — treino = 49,3, val = 58,7 |

**O desempenho no teste foi compatível com a validação?**  
Sim. O RMSE de teste (56,6) foi compatível com o de validação (58,7), confirmando boa generalização e que o conjunto de teste não foi contaminado durante o desenvolvimento.

**O que faria para melhorar com mais tempo?**  
Validação cruzada k-fold para estimativas mais robustas; busca de hiperparâmetros mais ampla com `GridSearchCV`; modelos de gradient boosting (XGBoost, LightGBM); e feature engineering com interações entre variáveis.
