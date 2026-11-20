import joblib

from modelo import treinar_modelo

# O app treina o modelo sozinho ao iniciar. Este script serve para gerar o .pkl
# localmente, caso queira usar o modelo fora do app.
modelo = treinar_modelo("dados_exemplo.csv")
joblib.dump(modelo, "modelo_otimizador_preco.pkl")
print("Modelo salvo como modelo_otimizador_preco.pkl")
