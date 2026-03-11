from sklearn.ensemble import IsolationForest

def detectar_anomalias(df):

    features = df[["Quantidade","Valor"]]

    model = IsolationForest(contamination=0.01)

    df["anomaly"] = model.fit_predict(features)

    return df