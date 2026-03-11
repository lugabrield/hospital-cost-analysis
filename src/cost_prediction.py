import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


def train_model(df):

    df_ml = df.copy()

    # remover preços inválidos
    df_ml = df_ml[df_ml["Preco_unitario"] > 0]

    # remover outliers extremos
    q1 = df_ml["Preco_unitario"].quantile(0.02)
    q99 = df_ml["Preco_unitario"].quantile(0.98)

    df_ml = df_ml[
        (df_ml["Preco_unitario"] >= q1) &
        (df_ml["Preco_unitario"] <= q99)
    ]

    y = df_ml["Preco_unitario"]

    X = df_ml[
        [
            "Material"
        ]
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("material", OneHotEncoder(handle_unknown="ignore"), ["Material"])
        ]
    )

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        random_state=42,
        n_jobs=-1
    )

    pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", model)
        ]
    )

    pipeline.fit(X, y)

    return pipeline