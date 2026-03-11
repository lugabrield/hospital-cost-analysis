import streamlit as st
import pandas as pd
import joblib

from sklearn.ensemble import IsolationForest


st.set_page_config(
    page_title="Hospital Cost Analysis",
    layout="wide"
)

st.title("Hospital Cost Analysis Dashboard")


# =====================================================
# CARREGAR DADOS
# =====================================================

@st.cache_data
def load_data():

    df = pd.read_csv("data/hospital_data_tratado.csv")

    return df


df = load_data()


# =====================================================
# CARREGAR MODELO TREINADO
# =====================================================

@st.cache_resource
def load_model():

    model = joblib.load("models/consumption_model.pkl")

    return model


consumption_model = load_model()


# =====================================================
# INDICADORES GERAIS
# =====================================================

st.header("Indicadores hospitalares")

col1, col2, col3 = st.columns(3)

custo_total = df["Custo_consumo"].sum()
consumo_total = df["Consumo"].sum()
entradas_total = df["Entrada"].sum()

col1.metric(
    "Custo total hospitalar",
    f"R$ {custo_total:,.2f}"
)

col2.metric(
    "Total consumido",
    int(consumo_total)
)

col3.metric(
    "Total de entradas",
    int(entradas_total)
)

st.divider()


# =====================================================
# EXPLORAR MATERIAL
# =====================================================

st.header("Explorar material")

material_busca = st.selectbox(
    "Selecione um material",
    sorted(df["Material"].unique())
)

material_df = df[df["Material"] == material_busca]

col1, col2, col3, col4 = st.columns(4)

custo_total_material = material_df["Custo_consumo"].sum()
preco_medio = material_df["Preco_unitario"].mean()
consumo_total_material = material_df["Consumo"].sum()

if consumo_total_material != 0:

    setor_top = (
        material_df.groupby("Setor")["Consumo"]
        .sum()
        .idxmax()
    )

else:

    setor_top = "Sem consumo"

col1.metric(
    "Custo total",
    f"R$ {custo_total_material:,.2f}"
)

col2.metric(
    "Preço médio",
    f"R$ {preco_medio:,.2f}"
)

col3.metric(
    "Quantidade consumida",
    int(consumo_total_material)
)

col4.metric(
    "Setor que mais usou",
    setor_top
)

st.subheader("Histórico do material")

historico = material_df[
    [
        "Setor",
        "Quantidade",
        "Valor",
        "Preco_unitario"
    ]
]

st.dataframe(historico.head(50))

st.divider()


# =====================================================
# EXPLORAR SETOR
# =====================================================

st.header("Explorar setor")

setor_busca = st.selectbox(
    "Selecione um setor",
    sorted(df["Setor"].unique())
)

setor_df = df[df["Setor"] == setor_busca]

custo_setor = setor_df["Custo_consumo"].sum()

st.metric(
    "Custo total do setor",
    f"R$ {custo_setor:,.2f}"
)

st.subheader("Top materiais consumidos")

top_materiais = (
    setor_df.groupby("Material")["Consumo"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

st.dataframe(top_materiais)

st.divider()


# =====================================================
# SIMULADOR DE COMPRA
# =====================================================

st.header("Simulador de compra")

materiais_modelo = sorted(df["Material"].unique())

col1, col2 = st.columns(2)

material = col1.selectbox(
    "Material",
    materiais_modelo
)

quantidade = col2.number_input(
    "Quantidade",
    min_value=1,
    value=1
)

if st.button("Simular compra"):

    material_df = df[df["Material"] == material]

    preco_medio = material_df["Preco_unitario"].mean()

    custo_total = preco_medio * quantidade

    st.success(
        f"Custo estimado da compra: R$ {custo_total:,.2f}"
    )

    st.info(
        f"Preço médio histórico: R$ {preco_medio:,.2f}"
    )


# =====================================================
# DETECÇÃO DE CONSUMO ANORMAL
# =====================================================

st.header("Detecção de consumo anormal")

consumo_df = df[df["Consumo"] > 0].copy()

features = consumo_df[["Consumo", "Preco_unitario"]]

model_anomaly = IsolationForest(
    contamination=0.02,
    random_state=42
)

consumo_df["anomaly"] = model_anomaly.fit_predict(features)

anomalias = consumo_df[consumo_df["anomaly"] == -1]

st.metric(
    "Consumos anormais detectados",
    len(anomalias)
)

st.subheader("Top consumos suspeitos")

anomalias_view = anomalias[
    [
        "Material",
        "Setor",
        "Consumo",
        "Preco_unitario"
    ]
]

st.dataframe(anomalias_view.head(20))

st.divider()


# =====================================================
# PREVISÃO DE CONSUMO
# =====================================================

st.header("Previsão de consumo por setor")

consumo_stats = (
    df.groupby(["Material", "Setor"])["Consumo"]
    .agg(["mean", "std"])
    .reset_index()
)

col1, col2 = st.columns(2)

material_pred = col1.selectbox(
    "Material para previsão",
    sorted(df["Material"].unique())
)

setor_pred = col2.selectbox(
    "Setor para previsão",
    sorted(df["Setor"].unique())
)

if st.button("Prever consumo"):

    filtro = consumo_stats[
        (consumo_stats["Material"] == material_pred)
        &
        (consumo_stats["Setor"] == setor_pred)
    ]

    if len(filtro) > 0:

        media = filtro["mean"].values[0]
        desvio = filtro["std"].values[0]

        minimo = media - desvio
        maximo = media + desvio

        st.success(
            f"Consumo esperado: {media:.2f} unidades"
        )

        st.info(
            f"Faixa normal: {minimo:.2f} – {maximo:.2f}"
        )

    else:

        st.warning(
            "Sem histórico suficiente para previsão."
        )

st.divider()


# =====================================================
# RECOMENDAÇÃO INTELIGENTE DE COMPRA
# =====================================================

st.header("Recomendação inteligente de compra")

col1, col2 = st.columns(2)

material_rec = col1.selectbox(
    "Material",
    sorted(df["Material"].unique()),
    key="rec_material"
)

setor_rec = col2.selectbox(
    "Setor",
    sorted(df["Setor"].unique()),
    key="rec_setor"
)

if st.button("Gerar recomendação de compra"):

    filtro = df[
        (df["Material"] == material_rec)
        &
        (df["Setor"] == setor_rec)
    ]

    if len(filtro) > 0:

        consumo_medio = filtro["Consumo"].mean()

        entradas = filtro["Entrada"].sum()
        consumo_total = filtro["Consumo"].sum()

        estoque_estimado = entradas - consumo_total

        fator_segurança = 2

        recomendacao = max(
            int(consumo_medio * fator_segurança - estoque_estimado),
            0
        )

        st.metric(
            "Estoque estimado",
            int(estoque_estimado)
        )

        st.metric(
            "Consumo médio",
            f"{consumo_medio:.2f}"
        )

        if recomendacao > 0:

            st.success(
                f"Recomendação de compra: {recomendacao} unidades"
            )

        else:

            st.info(
                "Estoque suficiente no momento."
            )

    else:

        st.warning(
            "Sem histórico suficiente para recomendação."
        )