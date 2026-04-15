import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

#from google.colab import files
#files.download('nome_do_arquivo.extensao')k

dados = pd.read_csv('real_estate_dataset.csv', sep=",")

#limpeza e pré-processamento dos dados
#print("head",dados.head())
#print("describe",dados.describe())
#dados.info() #mostra as colunas, tipos de dados e valores nulos
#print("Valores nulos:", dados.isnull().sum()) #se aparecer >0, tem valores nulos

#X = dados.drop("Price",axis=1) #removendo a coluna "Price" para usar como variável independente    y = dados["Price"]
#X = dados["Num_Bathrooms"].values.reshape(-1, 1) #definindo a coluna "Num_Bathrooms" como variável independente e convertendo para matriz 2D
X = dados[["Num_Bathrooms", "Num_Bedrooms", "Square_Feet"]]
y = dados["Price"] #definindo a coluna "Price" como variável dependente

modelo = LinearRegression()
modelo.fit(X, y)
print("Coeficiente:", modelo.coef_)
print("Intercepto:", modelo.intercept_)
print("R² quanto mais perto de 1, mais preciso:", modelo.score(X, y))
#print("Valor previsto para Num_Bathrooms=3:", modelo.predict([[3]]))
print("Valor previsto:", modelo.predict([[3, 4, 100],[2,2,200]])) #exemplo de previsão para um imóvel com 3 banheiros, 1500 sqft, 2 quartos e 1 garagem

# Visualização dos dados e da linha de regressão
plt.scatter(X["Num_Bathrooms"], y, color='blue', label='Dados Reais')
plt.scatter(X["Num_Bathrooms"], modelo.predict(X), color='red', label='Previsões do Modelo')
plt.xlabel('Número de Banheiros')
plt.ylabel('Preço')
plt.title('Regressão Linear - Preço vs Número de Banheiros')
plt.legend()
plt.show()    