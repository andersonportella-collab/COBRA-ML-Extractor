import streamlit as st
import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from scipy.optimize import differential_evolution

# =====================================================================
# FUNÇÕES MATEMÁTICAS DO COBRA-ML
# =====================================================================

def normalizacao_vetorial(X, tipos_criterios):
    R = np.zeros_like(X, dtype=float)
    _, n = X.shape
    for j in range(n):
        if tipos_criterios[j] == 'Benefício (Max)':
            norma = np.sqrt(np.sum(X[:, j]**2))
            R[:, j] = X[:, j] / norma if norma != 0 else 0
        else: # Custo
            X_inv = 1.0 / (X[:, j] + 1e-9)
            norma = np.sqrt(np.sum(X_inv**2))
            R[:, j] = X_inv / norma if norma != 0 else 0
    return R

def calcular_score_cobra(X, tipos_criterios, W_subjetivo, hyperparam):
    lam, mu_target, sigma = hyperparam
    lam = max(0.0, min(lam, 1.0))
    mu_target = max(0.0, min(mu_target, 1.0))
    sigma = max(0.15, sigma) 
    
    R = normalizacao_vetorial(X, tipos_criterios)
    
    # PSI e Modulação
    media_r = np.mean(R, axis=0)
    PV = np.sum((R - media_r)**2, axis=0)
    
    min_PV, max_PV = np.min(PV), np.max(PV)
    PV_star = (PV - min_PV) / (max_PV - min_PV) if max_PV != min_PV else np.zeros_like(PV)
    
    Phi = 1.0 - PV
    W_PSI = Phi / np.sum(Phi)
    
    G = np.exp(-((PV_star - mu_target)**2) / (2 * (sigma**2) + 1e-9))
    W_PSI_MOD_num = W_PSI * G
    W_PSI_MOD = W_PSI_MOD_num / np.sum(W_PSI_MOD_num)
    
    W_FINAL = lam * W_PSI_MOD + (1.0 - lam) * W_subjetivo
    W_FINAL = W_FINAL / np.sum(W_FINAL)
    
    V = R * W_FINAL
    
    v_positivo = np.max(V, axis=0)
    v_negativo = np.min(V, axis=0)
    
    D_positivo = np.sqrt(np.sum((V - v_positivo)**2, axis=1))
    D_negativo = np.sqrt(np.sum((V - v_negativo)**2, axis=1))
    
    Score = D_negativo / (D_positivo + D_negativo + 1e-9)
    return Score

def otimizar_parametros_offline(X, tipos_criterios, W_subjetivo, ranking_especialista,
                                seeds_reforco=(0, 1, 2, 7, 13, 21, 101, 202),
                                maxiter=500, popsize=35):
    """
    Otimizacao offline REFORCADA (multi-start).

    O tau de Kendall e uma funcao em degraus dos hiperparametros (lambda, mu, sigma).
    Por isso o differential_evolution com um unico seed pode ficar preso em otimos
    locais. Ex.: caso Egito dava tau=0.485 com seed=42, contra tau=0.697 numa busca
    mais forte, sem violar nenhuma restricao (sigma continua com piso 0.15).

    Estrategia (nunca pior que o original, deterministica):
      1. Reproduz o baseline original (seed=42, configuracao padrao);
      2. Roda multiplos seeds com busca mais intensa;
      3. Substitui o baseline SOMENTE quando encontra um tau ESTRITAMENTE maior.

    Consequencia: casos ja bem resolvidos pelo seed=42 mantem exatamente o mesmo
    rotulo (lambda, mu, sigma) validado antes; apenas casos presos em otimo local
    sao corrigidos.
    """
    bounds = [(0.0, 1.0), (0.0, 1.0), (0.15, 2.0)]
    EPS = 1e-6

    def funcao_objetivo(hyperparam):
        scores = calcular_score_cobra(X, tipos_criterios, W_subjetivo, hyperparam)
        ranking_cobra = np.argsort(np.argsort(-scores)) + 1
        tau, _ = kendalltau(ranking_cobra, ranking_especialista)
        if np.isnan(tau):
            return 1.0
        return -tau

    # 1. Baseline: comportamento original (seed=42, padrao)
    base = differential_evolution(funcao_objetivo, bounds, seed=42)
    melhor_x, melhor_tau = base.x, -base.fun

    # 2-3. Reforco multi-start: so troca se estritamente melhor
    for sd in seeds_reforco:
        res = differential_evolution(
            funcao_objetivo, bounds, seed=sd,
            maxiter=maxiter, popsize=popsize, tol=1e-10,
            mutation=(0.3, 1.7), recombination=0.9, polish=True
        )
        if -res.fun > melhor_tau + EPS:
            melhor_tau, melhor_x = -res.fun, res.x

    return melhor_x, melhor_tau

# =====================================================================
# INTERFACE STREAMLIT
# =====================================================================

st.set_page_config(page_title="COBRA-ML Data Miner", layout="wide")
st.title("🐍 COBRA-ML: Extrator de Rótulos Empíricos")
st.markdown("Insira os dados brutos de artigos Open Access para gerar os hiperparâmetros de treinamento.")

# Configuração da Matriz
col1, col2 = st.columns(2)
with col1:
    m_alt = st.number_input("Número de Alternativas", min_value=2, max_value=50, value=5)
with col2:
    n_crit = st.number_input("Número de Critérios", min_value=2, max_value=50, value=4)

st.divider()

# Preparação das Estruturas de Dados
st.subheader("1. Configuração dos Critérios")
df_criterios = pd.DataFrame({
    "Critério": [f"C{j+1}" for j in range(n_crit)],
    "Direção": ["Benefício (Max)"] * n_crit,
    "Peso Subjetivo (Artigo)": [1.0 / n_crit] * n_crit
})
edited_criterios = st.data_editor(df_criterios, use_container_width=True, hide_index=True)

st.subheader("2. Matriz de Decisão Bruta (Cole do artigo)")
df_matriz = pd.DataFrame(np.zeros((m_alt, n_crit)), columns=[f"C{j+1}" for j in range(n_crit)])
df_matriz.insert(0, "Alternativa", [f"A{i+1}" for i in range(m_alt)])
edited_matriz = st.data_editor(df_matriz, use_container_width=True, hide_index=True)

st.subheader("3. Ranking de Referência (Especialistas)")
df_ranking = pd.DataFrame({
    "Alternativa": [f"A{i+1}" for i in range(m_alt)],
    "Posição no Ranking Final": [i+1 for i in range(m_alt)]
})
edited_ranking = st.data_editor(df_ranking, use_container_width=True, hide_index=True)

# Processamento
if st.button("Executar Otimização COBRA-ML", type="primary"):
    with st.spinner("Otimizando parâmetros (busca reforçada multi-start)..."):
        # Extração
        X_raw = edited_matriz.drop(columns=["Alternativa"]).values.astype(float)
        tipos = edited_criterios["Direção"].tolist()
        w_sub = edited_criterios["Peso Subjetivo (Artigo)"].values.astype(float)
        w_sub = w_sub / np.sum(w_sub) # Normaliza pesos subjetivos
        ranking_ref = edited_ranking["Posição no Ranking Final"].values.astype(int)
        
        # Cálculo
        try:
            theta_opt, tau_max = otimizar_parametros_offline(X_raw, tipos, w_sub, ranking_ref)
            
            st.success("Otimização concluída com sucesso!")
            st.caption("Otimização reforçada: baseline seed=42 mais multi-start; "
                       "o rótulo só é substituído quando um τ estritamente maior é encontrado.")
            
            res_col1, res_col2, res_col3, res_col4 = st.columns(4)
            res_col1.metric("λ (Lambda)", f"{theta_opt[0]:.4f}")
            res_col2.metric("μ_target (Mu)", f"{theta_opt[1]:.4f}")
            res_col3.metric("σ (Sigma)", f"{theta_opt[2]:.4f}")
            res_col4.metric("Kendall (τ)", f"{tau_max:.4f}")
            
            # Preparar dado para exportação
            export_data = pd.DataFrame([{
                "Lambda": theta_opt[0],
                "Mu_target": theta_opt[1],
                "Sigma": theta_opt[2],
                "Kendall_Tau": tau_max,
                "n_alternativas": m_alt,
                "n_criterios": n_crit
            }])
            
            csv = export_data.to_csv(index=False)
            st.download_button(
                label="Baixar resultado para o Dataset de Treino (CSV)",
                data=csv,
                file_name="rotulo_cobra_ml.csv",
                mime="text/csv",
            )
            
        except Exception as e:
            st.error(f"Erro no processamento matemático: {e}. Verifique se a matriz não possui divisões por zero.")