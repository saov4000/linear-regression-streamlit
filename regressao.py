from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

#entradas
X = [[1], [2], [3], [4], [5]] #requer uma matriz 2D para o modelo de regressão linear 
#saídas
y = [2, 4, 6, 8, 10] #requer um vetor 1D para as saídas

modelo = LinearRegression()
#ajuste do modelo aos dados
modelo.fit(X, y)

print("Coeficiente:", modelo.coef_) #coeficiente de inclinação da linha de regressão
print("Intercepto:", modelo.intercept_) #intercepto da linha de regressão
print("R²:", modelo.score(X, y)) #coeficiente de determinação, que indica a proporção da variância em y que é explicada por X

# Previsão consistente
print("Valor previsto para X=6:", modelo.predict([[6]]))

# Gráfico de linha de regressão
plt.scatter(X, y)
plt.plot(X, modelo.predict(X))
plt.show()
