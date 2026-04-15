import streamlit as st
import numpy as np
from sklearn.linear_model import LinearRegression

# dados fictícios
X = np.array([[1], [2], [3], [4], [5]])
y = np.array([1500, 2000, 2500, 3000, 3500])

modelo = LinearRegression()
modelo.fit(X, y)

st.title("Previsão de Salário 💰")

anos = st.slider("Anos de experiência", 0, 10, 1)

previsao = modelo.predict([[anos]])

st.write(f"Salário estimado: R$ {previsao[0]:.2f}")