import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


print("Carregando dataset...")

df = pd.read_csv("data/hospital_data_tratado.csv")

df = df[df["Consumo"] > 0].copy()

print("Preparando dados...")

X = df[
    [
        "Material",
        "Setor"
    ]
]

y = df["Consumo"]


preprocess = ColumnTransformer(

    transformers=[

        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            ["Material", "Setor"]
        )

    ]

)


model = RandomForestRegressor(

    n_estimators=100,
    max_depth=20,
    random_state=42,
    n_jobs=-1

)


pipeline = Pipeline(

    steps=[

        ("prep", preprocess),
        ("model", model)

    ]

)


print("Treinando modelo...")

pipeline.fit(X, y)

print("Salvando modelo...")

joblib.dump(

    pipeline,
    "models/consumption_model.pkl"

)

print("Modelo salvo com sucesso!")