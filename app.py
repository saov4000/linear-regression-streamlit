import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# =========================
# CONFIGURAÇÃO DA PÁGINA
# =========================
st.set_page_config(page_title="Previsão de Imóveis", layout="wide")

st.title("🏠 Previsão de Preço de Imóvel")

# =========================
# CARREGAR DADOS
# =========================
dados = pd.read_csv("real_estate_dataset.csv")

# Features: Área e Número de quartos
X = dados[["Square_Feet", "Num_Bedrooms","Num_Bathrooms"]]
y = dados["Price"]

# =========================
# TREINAR MODELO
# =========================
modelo = LinearRegression()
modelo.fit(X, y)

# =========================
# INPUT DO USUÁRIO
# =========================
st.subheader("Selecione os dados do imóvel")

col_dados, col_grafico = st.columns([1, 1])

with col_dados:
    area = st.slider("Área (m²)", 
                 int(dados["Square_Feet"].min()), 
                 int(dados["Square_Feet"].max()), 
                 50)

    quartos = st.slider("Número de quartos", 
                 int(dados["Num_Bedrooms"].min()), 
                 int(dados["Num_Bedrooms"].max()), 
                 2)  # Valor padrão alterado para 2

    banheiros = st.slider("Número de banheiros",
                 int(dados["Num_Bathrooms"].min()),
                 int(dados["Num_Bathrooms"].max()),
                 1)  # Valor padrão alterado para 1

# =========================
# PREVISÃO
# =========================
    previsao = modelo.predict([[area, quartos, banheiros]])

    st.subheader("💰 Preço estimado")
    st.write(f"R$ {previsao[0]:,.2f}")  

    st.subheader("📈 Precisão do modelo")
    st.write(f"R²: {modelo.score(X, y):.2f}")

# =========================
# GRÁFICO CORRIGIDO
# ========================

with col_grafico:

    st.subheader("📊 Relação entre Área e Preço")

    fig, ax = plt.subplots()

# Pontos reais
    ax.scatter(dados["Square_Feet"], dados["Price"], alpha=0.5, label="Dados reais")

# Para a linha de regressão, precisamos manter o número de quartos fixo
# Vamos usar a média dos quartos ou o valor selecionado pelo usuário
    quartos_fixo = quartos  # ou use dados["Num_Bedrooms"].mean()
    banheiros_fixo = banheiros  # ou use dados["Num_Bathrooms"].mean()

# Criar previsões variando apenas a área
    x_range = np.linspace(dados["Square_Feet"].min(), dados["Square_Feet"].max(), 100)
    y_pred = []

    for area_val in x_range:
    # Para cada valor de área, faz previsão com o número fixo de quartos
        pred = modelo.predict([[area_val, quartos_fixo, banheiros_fixo]])
        y_pred.append(pred[0])

# Linha de regressão (tendência)
    ax.plot(x_range, y_pred, 'r-', label=f"Tendência ({quartos_fixo} quartos, {banheiros_fixo} banheiros)")

# Ponto da previsão do usuário
    ax.scatter(area, previsao[0], color='green', s=100, label="Sua previsão", zorder=5)

# Labels e legendas
    ax.set_xlabel("Área (m²)")
    ax.set_ylabel("Preço (R$)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    st.pyplot(fig)

# =========================
# INFORMAÇÕES ADICIONAIS
# ========================
    st.subheader("📊 Coeficientes do modelo")
    st.write(f"**Equação:** Preço = {modelo.intercept_:.2f} + ({modelo.coef_[0]:.2f} × Área) + ({modelo.coef_[1]:.2f} × Quartos)")
    st.write(f"- Cada m² adicional: + R$ {modelo.coef_[0]:.2f}")
    st.write(f"- Cada quarto adicional: + R$ {modelo.coef_[1]:.2f}")