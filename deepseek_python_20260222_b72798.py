#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tradução do código R de "Deu Match? Uma introdução às técnicas de pareamento"
RBCS (2024) – Bruno Schafer e Dalson Figueiredo
"""

# =============================================================================
# Instalação dos pacotes necessários (descomente se precisar instalar)
# =============================================================================
# !pip install pandas numpy matplotlib seaborn statsmodels causalinference openpyxl

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from causalinference import CausalModel
import warnings
warnings.filterwarnings('ignore')

# Configurações iniciais (análogo a options(digits=4, scipen=999))
pd.set_option('display.float_format', '{:.4f}'.format)
pd.set_option('display.max_columns', None)

# =============================================================================
# Figura 1 – Grafo direto acíclico (DAG) hipotético
# =============================================================================
import networkx as nx

G = nx.DiGraph()
G.add_edges_from([('z1', 'x1'), ('z1', 'y'), ('z2', 'y'), ('x1', 'y')])
pos = {'z1': (0, 1), 'z2': (2, 1), 'x1': (1, 0), 'y': (2, 0)}

plt.figure(figsize=(6, 4))
nx.draw_networkx(G, pos, with_labels=True, node_color='lightblue',
                 node_size=2000, arrowsize=20, font_size=15)
plt.axis('off')
plt.title('DAG hipotético', fontsize=14)
plt.show()

# =============================================================================
# Dados – leitura e limpeza
# =============================================================================
cand_dep = pd.read_excel("v_c.xlsx")
# Padronização dos nomes das variáveis (clean_names)
cand_dep.columns = [col.lower() for col in cand_dep.columns]

# Transformar votos em numérico
cand_dep['votos'] = pd.to_numeric(cand_dep['votos'], errors='coerce')
cand_dep['votos_per'] = (cand_dep['votos'] / cand_dep['eleitorado_1']) * 100

# Seleção de variáveis
cols = ['ano_eleicao', 'ano_2018', 'descricao_cargo', 'votos_per',
        'politico_profissional_estadual_nacional', 'branco', 'total_bens',
        'eleitorado_1', 'ideo_imputed', 'forca_partidaria', 'soma_campanha_ipca',
        'eleito', 'homem']
cand_dep = cand_dep[cols]

# Filtro: deputado federal a partir de 2014
cand_dep = cand_dep[(cand_dep['ano_eleicao'] >= 2014) &
                    (cand_dep['descricao_cargo'] == 'DEPUTADO FEDERAL')]

# Criação da variável mulher (1 para mulher, 0 para homem)
cand_dep['mulher'] = (cand_dep['homem'] == 0).astype(int)

# Transformações e novas variáveis
cand_dep['soma_campanha_ipca'] = pd.to_numeric(cand_dep['soma_campanha_ipca'], errors='coerce')
cand_dep['soma_eleitor'] = cand_dep['soma_campanha_ipca'] / cand_dep['eleitorado_1']

cand_dep['politico'] = pd.to_numeric(cand_dep['politico_profissional_estadual_nacional'], errors='coerce')
cand_dep['branco'] = pd.to_numeric(cand_dep['branco'], errors='coerce')
cand_dep['ano_2018'] = pd.to_numeric(cand_dep['ano_2018'], errors='coerce')
cand_dep['total_bens'] = pd.to_numeric(cand_dep['total_bens'], errors='coerce')
cand_dep['bens_total_ipca'] = cand_dep['total_bens'].fillna(0)
cand_dep['log_bens'] = np.log(cand_dep['bens_total_ipca'] + 1)

cand_dep['for_par'] = pd.to_numeric(cand_dep['forca_partidaria'], errors='coerce')
cand_dep['ideologia'] = pd.to_numeric(cand_dep['ideo_imputed'], errors='coerce')
cand_dep['eleitorado'] = np.log(cand_dep['eleitorado_1'])

# Base final com remoção de NAs
final_cols = ['ano_eleicao', 'ano_2018', 'mulher', 'politico', 'branco', 'log_bens',
              'eleitorado', 'ideologia', 'for_par', 'soma_eleitor', 'votos_per']
cand_dep_NA = cand_dep[final_cols].dropna().copy()

# =============================================================================
# Gráfico 3 – Média de votos por gênero e eleição
# =============================================================================
plot_data = cand_dep_NA.copy()
plot_data['genero'] = plot_data['mulher'].map({0: 'Man', 1: 'Woman'})
plot_data['eleicao'] = plot_data['ano_2018'].map({0: '2014', 1: '2018'})

plot_summary = (plot_data.groupby(['genero', 'eleicao'])['votos_per']
                .agg(['mean', 'std', 'count'])
                .reset_index())
plot_summary.columns = ['genero', 'eleicao', 'media_votos', 'std_votos', 'n']
plot_summary['dp_votos'] = plot_summary['std_votos'] / np.sqrt(plot_summary['n'])
plot_summary['upper'] = plot_summary['media_votos'] + 1.96 * plot_summary['dp_votos']
plot_summary['lower'] = plot_summary['media_votos'] - 1.96 * plot_summary['dp_votos']

plt.figure(figsize=(8, 6))
for gen in ['Man', 'Woman']:
    subset = plot_summary[plot_summary['genero'] == gen]
    plt.errorbar(subset['eleicao'], subset['media_votos'],
                 yerr=[subset['media_votos'] - subset['lower'],
                       subset['upper'] - subset['media_votos']],
                 fmt='o-', capsize=5, label=gen, linewidth=2, markersize=8)
plt.xlabel('')
plt.ylabel('Average Percentage of Votes')
plt.legend(title='Gender')
plt.tight_layout()
plt.show()

# =============================================================================
# Pareamento – CEM (Coarsened Exact Matching)
# =============================================================================
# Variáveis para o pareamento
covariates = ['politico', 'branco', 'log_bens', 'eleitorado',
              'ideologia', 'for_par', 'soma_eleitor', 'ano_2018']
X = cand_dep_NA[covariates].values
y = cand_dep_NA['votos_per'].values
t = cand_dep_NA['mulher'].astype(int).values

# Modelo causal com CEM
cm_cem = CausalModel(y, t, X)
cm_cem.est_via_cem()

# Extrair amostra pareada
Y_m_cem, D_m_cem, X_m_cem = cm_cem.matched_data
matched_df_cem = pd.DataFrame(X_m_cem, columns=covariates)
matched_df_cem['votos_per'] = Y_m_cem
matched_df_cem['mulher'] = D_m_cem

# =============================================================================
# Pareamento – PSM (Propensity Score Matching)
# =============================================================================
cm_psm = CausalModel(y, t, X)
cm_psm.est_via_psm()
Y_m_psm, D_m_psm, X_m_psm = cm_psm.matched_data
matched_df_psm = pd.DataFrame(X_m_psm, columns=covariates)
matched_df_psm['votos_per'] = Y_m_psm
matched_df_psm['mulher'] = D_m_psm

# =============================================================================
# Função para calcular o SMD (Standardized Mean Difference)
# =============================================================================
def compute_smd(data, treatment_col, cov_list):
    treated = data[data[treatment_col] == 1]
    control = data[data[treatment_col] == 0]
    smd_vals = {}
    for c in cov_list:
        mean_t = treated[c].mean()
        mean_c = control[c].mean()
        var_t = treated[c].var(ddof=1)
        var_c = control[c].var(ddof=1)
        pooled_sd = np.sqrt((var_t + var_c) / 2)
        smd_vals[c] = (mean_t - mean_c) / pooled_sd
    return pd.Series(smd_vals)

# SMD antes e depois
smd_before = compute_smd(cand_dep_NA, 'mulher', covariates)
smd_cem = compute_smd(matched_df_cem, 'mulher', covariates)
smd_psm = compute_smd(matched_df_psm, 'mulher', covariates)

# Gráficos de balanceamento (Figuras 4 e 5)
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
smd_before.sort_values().plot(kind='barh', ax=axes[0], color='steelblue', edgecolor='black')
axes[0].axvline(0, color='gray', linestyle='--')
axes[0].set_title('Antes do Pareamento', fontsize=14)
axes[0].set_xlabel('Diferença Padronizada (SMD)')

smd_cem.sort_values().plot(kind='barh', ax=axes[1], color='green', edgecolor='black')
axes[1].axvline(0, color='gray', linestyle='--')
axes[1].set_title('Após CEM', fontsize=14)
axes[1].set_xlabel('Diferença Padronizada (SMD)')
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
smd_before.sort_values().plot(kind='barh', ax=axes[0], color='steelblue', edgecolor='black')
axes[0].axvline(0, color='gray', linestyle='--')
axes[0].set_title('Antes do Pareamento', fontsize=14)
axes[0].set_xlabel('Diferença Padronizada (SMD)')

smd_psm.sort_values().plot(kind='barh', ax=axes[1], color='red', edgecolor='black')
axes[1].axvline(0, color='gray', linestyle='--')
axes[1].set_title('Após PSM', fontsize=14)
axes[1].set_xlabel('Diferença Padronizada (SMD)')
plt.tight_layout()
plt.show()

# =============================================================================
# Modelos de regressão linear
# =============================================================================
# Modelo 1 – base original
modelo_1 = smf.ols('votos_per ~ mulher', data=cand_dep_NA).fit()
print("\n=== Modelo 1: base original ===\n")
print(modelo_1.summary())

# Modelo 2 – após CEM
modelo_2 = smf.ols('votos_per ~ mulher', data=matched_df_cem).fit()
print("\n=== Modelo 2: após CEM ===\n")
print(modelo_2.summary())

# Modelo 3 – após PSM
modelo_3 = smf.ols('votos_per ~ mulher', data=matched_df_psm).fit()
print("\n=== Modelo 3: após PSM ===\n")
print(modelo_3.summary())

# =============================================================================
# Gráfico dos coeficientes (equivalente a plot_summs)
# =============================================================================
def plot_coef_comparison(models, labels):
    coefs = [m.params['mulher'] for m in models]
    ci_low = [m.params['mulher'] - 1.96 * m.bse['mulher'] for m in models]
    ci_upp = [m.params['mulher'] + 1.96 * m.bse['mulher'] for m in models]
    x = np.arange(len(models))
    plt.figure(figsize=(8, 5))
    plt.errorbar(x, coefs, yerr=[coefs[i] - ci_low[i] for i in range(len(models))],
                 fmt='o', capsize=5, markersize=10, color='darkblue')
    plt.axhline(0, color='gray', linestyle='--')
    plt.xticks(x, labels)
    plt.ylabel('Coeficiente para mulher')
    plt.title('Efeito do tratamento estimado nos diferentes modelos')
    plt.tight_layout()
    plt.show()

plot_coef_comparison([modelo_1, modelo_2, modelo_3], ['Completo', 'CEM', 'PSM'])

# =============================================================================
# Modelo com variáveis de controle (modelo_11)
# =============================================================================
formula_controle = ('votos_per ~ mulher + politico + branco + log_bens + '
                    'eleitorado + ideologia + for_par + soma_eleitor + ano_2018')
modelo_11 = smf.ols(formula_controle, data=cand_dep_NA).fit()
print("\n=== Modelo 11: com controles (base original) ===\n")
print(modelo_11.summary())

# =============================================================================
# Tabela comparativa (equivalente a stargazer)
# =============================================================================
from statsmodels.iolib.summary2 import summary_col

info_dict = {'R²': lambda x: f"{x.rsquared:.3f}",
             'N': lambda x: f"{int(x.nobs)}"}

tabela = summary_col([modelo_1, modelo_2, modelo_3, modelo_11],
                     float_format='%.4f',
                     stars=True,
                     model_names=['Modelo 1', 'Modelo 2', 'Modelo 3', 'Modelo 11'],
                     info_dict=info_dict)
print("\n=== Tabela comparativa dos modelos ===\n")
print(tabela)