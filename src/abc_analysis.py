import pandas as pd

def calculate_abc(df):

    abc = df.groupby("Material")["Custo_consumo"].sum().sort_values(ascending=False)

    abc = abc.reset_index()
    abc.columns = ["Material", "Custo_total"]

    abc["percentual"] = abc["Custo_total"] / abc["Custo_total"].sum()
    abc["percentual_acumulado"] = abc["percentual"].cumsum()

    def classe_abc(p):

        if p <= 0.8:
            return "A"
        elif p <= 0.95:
            return "B"
        else:
            return "C"

    abc["classe"] = abc["percentual_acumulado"].apply(classe_abc)

    return abc