"""Pré-calcula os perfis de saúde fora da aplicação Streamlit.

Executar no computador de desenvolvimento: python precalcular_kmeans.py
O servidor lê apenas o CSV gerado; este script não é importado pelo app.py.
"""
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
INDICADORES = ["life_expectancy", "under5_mortality", "maternal_mortality"]
PERFIS = ["Mortalidade reduzida", "Intermédio", "Mortalidade elevada"]


def main():
    dados = pd.read_csv(BASE / "health_indicators.csv")
    dados["country_code"] = dados["country_code"].astype("string").str.strip()

    referencia = dados.loc[dados["year"] == 2023].dropna(subset=INDICADORES).copy()
    scaler = StandardScaler()
    x_ref = scaler.fit_transform(referencia[INDICADORES])
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    referencia["cluster"] = kmeans.fit_predict(x_ref)

    ordem = (referencia.groupby("cluster")["under5_mortality"]
             .median().sort_values().index.tolist())
    nomes = dict(zip(ordem, PERFIS))

    validos = dados.dropna(subset=INDICADORES + ["country_code"]).copy()
    validos["perfil_saude"] = pd.Series(
        kmeans.predict(scaler.transform(validos[INDICADORES])), index=validos.index
    ).map(nomes)
    resultado = (validos[["country_code", "year", "perfil_saude"]]
                 .sort_values(["country_code", "year"]).reset_index(drop=True))
    assert not resultado.duplicated(["country_code", "year"]).any()
    destino = BASE / "perfis_saude_kmeans.csv"
    resultado.to_csv(destino, index=False, encoding="utf-8")
    print(f"Geradas {len(resultado)} classificações de {resultado.year.min()} a {resultado.year.max()}.")
    print(f"Treino: {len(referencia)} países com dados completos em 2023.")
    print(f"Ficheiro: {destino}")


if __name__ == "__main__":
    main()
