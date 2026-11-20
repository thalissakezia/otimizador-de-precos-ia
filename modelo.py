import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

FEATURES = ["preco_custo", "concorrente_preco_medio", "categoria"]
ALVO = "preco_atual"


def treinar_modelo(caminho_csv="dados_exemplo.csv"):
    df = pd.read_csv(caminho_csv).dropna(subset=FEATURES + [ALVO])

    preparo = ColumnTransformer(
        [("categoria", OneHotEncoder(handle_unknown="ignore"), ["categoria"])],
        remainder="passthrough",
    )
    modelo = Pipeline([
        ("preparo", preparo),
        ("regressor", RandomForestRegressor(n_estimators=200, random_state=42)),
    ])
    modelo.fit(df[FEATURES], df[ALVO])
    return modelo
