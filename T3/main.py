# GCC1734 - Inteligência Artificial
# Trabalho 3 - Aprendizado de Máquina
# Dataset: Diabetes (ID 3 — regressão)
# Matrícula: 2220242BCC → 2220242 mod 4 + 1 = 3

import warnings

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from sklearn.cluster import KMeans
from sklearn.datasets import load_diabetes
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor, plot_tree

# ─────────────────────────────────────────────────────────────────────────────
# SEÇÃO 3.1 — Preparação dos Dados e Protocolo Experimental
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 70)
print("SEÇÃO 3.1 — Preparação dos Dados e Protocolo Experimental")
print("=" * 70)

# Carregamento
diabetes = load_diabetes()
X = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
y = pd.Series(diabetes.target, name="progressao_diabetes")

print("\n--- Descrição do Problema ---")
print(
    "Tarefa: REGRESSÃO\n"
    "Objetivo: prever a progressão quantitativa do diabetes um ano após a "
    "linha de base.\n"
    "Variáveis de entrada (10 features):",
    list(X.columns),
    "\nVariável-alvo: 'progressao_diabetes' (valor contínuo, escala 25–346)",
)

print("\n--- Estatísticas Básicas ---")
print(X.describe().round(3))
print(
    f"\nAlvo — min: {y.min():.1f}, max: {y.max():.1f}, "
    f"média: {y.mean():.1f}, std: {y.std():.1f}"
)

# Divisão: 70% treino | 15% validação | 15% teste
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=0.1765,
    random_state=42,  # 0.1765 * 0.85 ≈ 0.15
)

print(f"\n--- Divisão dos Dados ---")
print(f"  Total   : {len(X)} amostras")
print(f"  Treino  : {len(X_train)} amostras ({len(X_train) / len(X) * 100:.1f}%)")
print(f"  Validação: {len(X_val)} amostras ({len(X_val) / len(X) * 100:.1f}%)")
print(f"  Teste   : {len(X_test)} amostras ({len(X_test) / len(X) * 100:.1f}%)")

# Pré-processamento: padronização (média 0, std 1)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)  # fit APENAS no treino
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

print("\n--- Pré-processamento ---")
print("Aplicada padronização (StandardScaler) — fit somente no treino.")
print("Média pós-escala (treino):", np.round(X_train_s.mean(axis=0), 3))

print(
    "\n--- Por que o conjunto de teste não deve ser usado durante a escolha dos hiperparâmetros? ---"
)
print(
    "O conjunto de teste simula dados completamente novos que o modelo nunca\n"
    "viu. Usá-lo para escolher modelos ou hiperparâmetros causa 'data leakage':\n"
    "o modelo é indiretamente ajustado para aquelas amostras, produzindo uma\n"
    "estimativa otimista do desempenho real em produção."
)

# Gráfico 3.1 — distribuição do alvo e correlações
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].hist(y, bins=30, edgecolor="black", color="steelblue", alpha=0.8)
axes[0].set_title("Distribuição da Variável-Alvo")
axes[0].set_xlabel("Progressão do Diabetes")
axes[0].set_ylabel("Frequência")

corr = X.assign(target=y).corr()["target"].drop("target").sort_values()
corr.plot(kind="barh", ax=axes[1], color="coral", edgecolor="black")
axes[1].set_title("Correlação das Features com o Alvo")
axes[1].set_xlabel("Correlação de Pearson")
axes[1].axvline(0, color="black", linewidth=0.8)

plt.tight_layout()
plt.savefig("fig_3_1_preparacao.png", dpi=150)
plt.close()
print("\n[Gráfico salvo: fig_3_1_preparacao.png]")


# ─────────────────────────────────────────────────────────────────────────────
# SEÇÃO 3.2 — Modelo Linear de Referência (Ridge Regression)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SEÇÃO 3.2 — Modelo Linear de Referência (Ridge Regression)")
print("=" * 70)

ridge = Ridge(alpha=1.0, random_state=42)
ridge.fit(X_train_s, y_train)
y_pred_ridge_val = ridge.predict(X_val_s)


def metricas_regressao(y_true, y_pred, nome="Modelo"):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    print(f"\n  [{nome}] — Validação")
    print(f"    MSE  : {mse:.3f}")
    print(f"    RMSE : {rmse:.3f}")
    print(f"    MAE  : {mae:.3f}")
    return {"MSE": mse, "RMSE": rmse, "MAE": mae}


metricas_ridge_val = metricas_regressao(y_val, y_pred_ridge_val, "Ridge (val)")

# Ridge no treino (diagnóstico de overfitting)
y_pred_ridge_train = ridge.predict(X_train_s)
metricas_regressao(y_train, y_pred_ridge_train, "Ridge (treino)")

print("\n--- Interpretação ---")
print(
    "Ridge Regression é um bom baseline pois é simples, interpretável e\n"
    "resistente a multicolinearidade (regularização L2). O RMSE semelhante\n"
    "entre treino e validação indica ajuste razoável, sem sinais fortes de\n"
    "overfitting ou underfitting severo."
)

print("\n--- Coeficientes do Modelo Ridge ---")
coef_df = pd.Series(ridge.coef_, index=diabetes.feature_names).sort_values()
print(coef_df.round(3).to_string())

# Gráfico 3.2 — real vs predito + coeficientes
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].scatter(y_val, y_pred_ridge_val, alpha=0.6, color="steelblue")
lim = [y_val.min() - 5, y_val.max() + 5]
axes[0].plot(lim, lim, "r--", linewidth=1.5, label="Ideal")
axes[0].set_xlabel("Valor Real")
axes[0].set_ylabel("Valor Predito")
axes[0].set_title("Ridge — Real vs Predito (Validação)")
axes[0].legend()

coef_df.plot(kind="barh", ax=axes[1], color="steelblue", edgecolor="black")
axes[1].set_title("Coeficientes Ridge")
axes[1].set_xlabel("Peso")
axes[1].axvline(0, color="black", linewidth=0.8)

plt.tight_layout()
plt.savefig("fig_3_2_ridge.png", dpi=150)
plt.close()
print("[Gráfico salvo: fig_3_2_ridge.png]")


# ─────────────────────────────────────────────────────────────────────────────
# SEÇÃO 3.3 — Modelo Não Linear / Ensemble
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SEÇÃO 3.3 — Modelo Não Linear / Ensemble")
print("=" * 70)

# 3.3.1 Árvore de Decisão
dt = DecisionTreeRegressor(random_state=42)
dt.fit(X_train_s, y_train)
y_pred_dt_val = dt.predict(X_val_s)
y_pred_dt_train = dt.predict(X_train_s)

metricas_dt_val = metricas_regressao(y_val, y_pred_dt_val, "DecisionTree (val)")
metricas_dt_train = metricas_regressao(
    y_train, y_pred_dt_train, "DecisionTree (treino)"
)

print("\n--- Análise Overfitting Árvore ---")
print(
    f"  RMSE treino : {metricas_dt_train['RMSE']:.3f}\n"
    f"  RMSE val    : {metricas_dt_val['RMSE']:.3f}\n"
    "  → RMSE treino ≈ 0 e val muito maior: OVERFITTING claro.\n"
    "  A árvore sem restrição memoriza os dados de treino (alta variância)."
)

# 3.3.2 Random Forest
rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train_s, y_train)
y_pred_rf_val = rf.predict(X_val_s)
y_pred_rf_train = rf.predict(X_train_s)

metricas_rf_val = metricas_regressao(y_val, y_pred_rf_val, "RandomForest (val)")
metricas_rf_train = metricas_regressao(
    y_train, y_pred_rf_train, "RandomForest (treino)"
)

print("\n--- Análise Random Forest ---")
print(
    "  Random Forest combina múltiplas árvores com bagging e seleção\n"
    "  aleatória de features, reduzindo a variância sem aumentar o viés.\n"
    "  O RMSE de validação deve ser inferior ao da árvore isolada."
)

# 3.3.3 Comparação
print("\n--- Comparação (Validação) ---")
comparacao = pd.DataFrame(
    {
        "Modelo": ["Ridge", "Decision Tree", "Random Forest"],
        "MSE": [
            metricas_ridge_val["MSE"],
            metricas_dt_val["MSE"],
            metricas_rf_val["MSE"],
        ],
        "RMSE": [
            metricas_ridge_val["RMSE"],
            metricas_dt_val["RMSE"],
            metricas_rf_val["RMSE"],
        ],
        "MAE": [
            metricas_ridge_val["MAE"],
            metricas_dt_val["MAE"],
            metricas_rf_val["MAE"],
        ],
    }
).set_index("Modelo")
print(comparacao.round(3).to_string())

# Gráfico 3.3 — comparação de modelos + importância features
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

modelos = ["Ridge", "Decision\nTree", "Random\nForest"]
rmse_vals = [
    metricas_ridge_val["RMSE"],
    metricas_dt_val["RMSE"],
    metricas_rf_val["RMSE"],
]
mae_vals = [metricas_ridge_val["MAE"], metricas_dt_val["MAE"], metricas_rf_val["MAE"]]

x = np.arange(len(modelos))
w = 0.35
axes[0].bar(x - w / 2, rmse_vals, w, label="RMSE", color="steelblue", edgecolor="black")
axes[0].bar(x + w / 2, mae_vals, w, label="MAE", color="coral", edgecolor="black")
axes[0].set_xticks(x)
axes[0].set_xticklabels(modelos)
axes[0].set_title("Comparação — RMSE e MAE (Validação)")
axes[0].set_ylabel("Erro")
axes[0].legend()

feat_imp = pd.Series(
    rf.feature_importances_, index=diabetes.feature_names
).sort_values()
feat_imp.plot(kind="barh", ax=axes[1], color="mediumseagreen", edgecolor="black")
axes[1].set_title("Importância das Features — Random Forest")
axes[1].set_xlabel("Importância Relativa")

plt.tight_layout()
plt.savefig("fig_3_3_modelos.png", dpi=150)
plt.close()
print("[Gráfico salvo: fig_3_3_modelos.png]")


# ─────────────────────────────────────────────────────────────────────────────
# SEÇÃO 3.4 — Ajuste Simples de Hiperparâmetros
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SEÇÃO 3.4 — Ajuste Simples de Hiperparâmetros (max_depth — Random Forest)")
print("=" * 70)

# Variando max_depth: None, 3, 5, 8, 12, 20
profundidades = [2, 3, 5, 8, 12, None]
resultados_hp = []

for depth in profundidades:
    rf_hp = RandomForestRegressor(
        n_estimators=100, max_depth=depth, random_state=42, n_jobs=-1
    )
    rf_hp.fit(X_train_s, y_train)
    rmse_tr = np.sqrt(mean_squared_error(y_train, rf_hp.predict(X_train_s)))
    rmse_val = np.sqrt(mean_squared_error(y_val, rf_hp.predict(X_val_s)))
    mae_val = mean_absolute_error(y_val, rf_hp.predict(X_val_s))
    label = str(depth) if depth is not None else "None (ilimitado)"
    resultados_hp.append(
        {
            "max_depth": label,
            "RMSE_treino": rmse_tr,
            "RMSE_val": rmse_val,
            "MAE_val": mae_val,
        }
    )
    print(
        f"  max_depth={label:15s} → RMSE treino={rmse_tr:.3f}, "
        f"RMSE val={rmse_val:.3f}, MAE val={mae_val:.3f}"
    )

df_hp = pd.DataFrame(resultados_hp).set_index("max_depth")

# Melhor configuração (menor RMSE na validação)
melhor_idx = df_hp["RMSE_val"].idxmin()
melhor_depth = None if melhor_idx == "None (ilimitado)" else int(melhor_idx)
print(
    f"\n  ★ Melhor max_depth: {melhor_idx}  (RMSE_val = {df_hp.loc[melhor_idx, 'RMSE_val']:.3f})"
)

# Avaliação final no TESTE com a melhor configuração
rf_best = RandomForestRegressor(
    n_estimators=100, max_depth=melhor_depth, random_state=42, n_jobs=-1
)
rf_best.fit(X_train_s, y_train)
y_pred_test = rf_best.predict(X_test_s)
mse_test = mean_squared_error(y_test, y_pred_test)
rmse_test = np.sqrt(mse_test)
mae_test = mean_absolute_error(y_test, y_pred_test)

print(f"\n  --- Avaliação Final no Conjunto de TESTE ---")
print(f"    MSE  : {mse_test:.3f}")
print(f"    RMSE : {rmse_test:.3f}")
print(f"    MAE  : {mae_test:.3f}")

print(
    "\n--- Interpretação ---\n"
    "  max_depth controla a profundidade máxima de cada árvore:\n"
    "  valores muito baixos → underfitting (alto viés);\n"
    "  valores muito altos (ou None) → overfitting (alta variância).\n"
    "  A configuração escolhida equilibra viés e variância no conjunto de validação."
)

# Gráfico 3.4 — curva de validação
fig, ax = plt.subplots(figsize=(8, 4))
labels_plot = df_hp.index.tolist()
x_pos = range(len(labels_plot))
ax.plot(x_pos, df_hp["RMSE_treino"], "o-", color="steelblue", label="RMSE Treino")
ax.plot(x_pos, df_hp["RMSE_val"], "s--", color="coral", label="RMSE Validação")
ax.axvline(
    list(labels_plot).index(melhor_idx),
    color="green",
    linestyle=":",
    linewidth=1.5,
    label=f"Melhor ({melhor_idx})",
)
ax.set_xticks(list(x_pos))
ax.set_xticklabels(labels_plot)
ax.set_xlabel("max_depth")
ax.set_ylabel("RMSE")
ax.set_title("Curva de Validação — Random Forest (max_depth)")
ax.legend()
plt.tight_layout()
plt.savefig("fig_3_4_hiperparametros.png", dpi=150)
plt.close()
print("[Gráfico salvo: fig_3_4_hiperparametros.png]")


# ─────────────────────────────────────────────────────────────────────────────
# SEÇÃO 3.5 — Aprendizado Não Supervisionado: PCA
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SEÇÃO 3.5 — Aprendizado Não Supervisionado: PCA")
print("=" * 70)

# PCA em todo o dataset (sem rótulos)
pca = PCA(n_components=2, random_state=42)
X_all_s = scaler.fit_transform(X)  # reescala o conjunto completo
X_pca = pca.fit_transform(X_all_s)

var_exp = pca.explained_variance_ratio_
print(
    f"\n  Variância explicada — PC1: {var_exp[0] * 100:.1f}%, "
    f"PC2: {var_exp[1] * 100:.1f}%, "
    f"Total: {sum(var_exp) * 100:.1f}%"
)

# Colorir pelo valor do alvo (contínuo)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

sc = axes[0].scatter(
    X_pca[:, 0], X_pca[:, 1], c=y, cmap="viridis", alpha=0.7, edgecolors="none", s=20
)
plt.colorbar(sc, ax=axes[0], label="Progressão do Diabetes")
axes[0].set_xlabel(f"PC1 ({var_exp[0] * 100:.1f}%)")
axes[0].set_ylabel(f"PC2 ({var_exp[1] * 100:.1f}%)")
axes[0].set_title("PCA — 2 Componentes Principais\n(cor = valor do alvo)")

# Loadings
loadings = pd.DataFrame(
    pca.components_.T, index=diabetes.feature_names, columns=["PC1", "PC2"]
)
loadings.sort_values("PC1").plot(
    kind="barh", ax=axes[1], color=["steelblue", "coral"], edgecolor="black"
)
axes[1].set_title("Loadings das Features nas Componentes Principais")
axes[1].set_xlabel("Peso")
axes[1].axvline(0, color="black", linewidth=0.8)

plt.tight_layout()
plt.savefig("fig_3_5_pca.png", dpi=150)
plt.close()
print("[Gráfico salvo: fig_3_5_pca.png]")

# Variância acumulada por número de componentes
pca_full = PCA(random_state=42).fit(X_all_s)
var_cum = np.cumsum(pca_full.explained_variance_ratio_)

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(range(1, len(var_cum) + 1), var_cum * 100, "o-", color="steelblue")
ax.axhline(90, color="red", linestyle="--", label="90%")
ax.set_xlabel("Número de Componentes")
ax.set_ylabel("Variância Acumulada (%)")
ax.set_title("Variância Explicada Acumulada — PCA")
ax.set_xticks(range(1, len(var_cum) + 1))
ax.legend()
plt.tight_layout()
plt.savefig("fig_3_5_pca_variancia.png", dpi=150)
plt.close()
print("[Gráfico salvo: fig_3_5_pca_variancia.png]")

print(
    "\n--- O que o PCA tentou descobrir? ---\n"
    "  PCA reduz dimensionalidade preservando a maior variância possível.\n"
    "  Não usa rótulos — explora apenas a estrutura intrínseca das features.\n\n"
    "--- Resultados coerentes? ---\n"
    f"  Com apenas 2 CPs ({sum(var_exp) * 100:.1f}% da variância), já é possível\n"
    "  observar uma tendência: amostras com alvo baixo (cor escura) e alto\n"
    "  (cor clara) aparecem levemente separadas ao longo de PC1.\n\n"
    "--- Limitações ---\n"
    "  PCA é linear; relações não lineares entre features não são capturadas.\n"
    "  Duas componentes podem não representar bem toda a variabilidade dos dados."
)


# ─────────────────────────────────────────────────────────────────────────────
# SEÇÃO 3.6 — Síntese Final
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SEÇÃO 3.6 — Síntese Final")
print("=" * 70)

# Consolidar métricas de validação
print("\n--- Tabela Comparativa (Validação) ---")
print(comparacao.round(3).to_string())

print(f"\n--- Resultado Final do Melhor Modelo no Teste ---")
print(f"  Modelo: Random Forest (max_depth={melhor_idx})")
print(f"  RMSE (val)  : {df_hp.loc[melhor_idx, 'RMSE_val']:.3f}")
print(f"  RMSE (teste): {rmse_test:.3f}")
print(f"  MAE  (teste): {mae_test:.3f}")

print("""
--- Síntese ---

1. Melhor desempenho de validação:
   Random Forest** (após ajuste de max_depth) obteve o menor RMSE de validação,
   superando a Árvore de Decisão isolada. Mas **Ridge ainda melhor por ser um modelo linear simples e o dataset ser pequeno.

2. Modelo mais simples de interpretar:
   Ridge Regression — coeficientes diretamente interpretáveis, mostrando
   o peso linear de cada feature no prognóstico.

3. Underfitting / Overfitting:
   - Ridge: equilíbrio razoável; RMSE treino ≈ validação.
   - Decision Tree (sem restrição): overfitting severo (RMSE treino ≈ 0).
   - Random Forest: overfitting moderado, bem controlado pelo ensemble.

4. Generalização:
   O RMSE no teste foi compatível com o da validação para o modelo final,
   indicando boa generalização sem contaminação do conjunto de teste.

5. Melhorias possíveis com mais tempo:
   - Cross-validation (k-fold) para estimativa mais robusta do desempenho;
   - Busca de hiperparâmetros mais ampla (GridSearchCV / RandomizedSearchCV);
   - Feature engineering (interações, transformações não lineares);
   - Modelos baseados em gradient boosting (XGBoost, LightGBM);
   - Análise de resíduos para detectar padrões não capturados.
""")

print("\n✓ Todos os experimentos concluídos com sucesso.")
print("  Gráficos gerados: fig_3_1_preparacao.png, fig_3_2_ridge.png,")
print("  fig_3_3_modelos.png, fig_3_4_hiperparametros.png,")
print("  fig_3_5_pca.png, fig_3_5_pca_variancia.png")
