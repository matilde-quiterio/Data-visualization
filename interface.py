import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

################################################################################
#------------------------Configuração inicial da página do Streamlit------------
st.set_page_config(
    page_title="Dashboard de Saúde - OMS",
    layout="wide",
    page_icon="",
)

# Função para carregar os dados (com cache para otimizar a performance)
@st.cache_data
def carregar_dados():
    df = pd.read_csv("health_indicators.csv")
    df['country_name'] = df['country_name'].str.strip()
    df['income_level'] = df['income_level'].str.strip()
    return df

dados = carregar_dados()

                                # --- BARRA LATERAL (FILTROS) ---
st.sidebar.header("Filtros Globais")

                                # --- Filtros ---
# Filtro de Intervalo de Anos (para as séries temporais)
anos_min, anos_max = int(dados['year'].min()), int(dados['year'].max())
intervalo_anos = st.sidebar.slider("Selecione o Intervalo de Anos:", anos_min, anos_max, (anos_min, anos_max)) 

# Filtro de País 
lista_paises = ["Todos"] + sorted(dados['country_name'].unique())
pais_escolhido = st.sidebar.selectbox("Selecione o País:", options=lista_paises)


# Filtro de Grupo de Rendimento
lista_rendimentos = ["Todos"] + sorted(dados['income_level'].dropna().unique())
rendimento_escolhido = st.sidebar.selectbox("Selecione o Grupo de Rendimento:", options=lista_rendimentos)

#----------------------------------------Conteúdo-------------------------------------- 

#Cabeçalho Principal do Dashboard
st.title("Análise de Indicadores de saúde")
st.markdown("---")

from perguntas.pergunta1 import mostrar_pergunta_1
from perguntas.pergunta2 import mostrar_pergunta_2
from perguntas.pergunta3 import mostrar_pergunta_3

# As três perguntas mantêm as variáveis e os filtros já existentes.
mostrar_pergunta_1(dados, intervalo_anos, pais_escolhido, rendimento_escolhido)
mostrar_pergunta_2(dados, pais_escolhido)
mostrar_pergunta_3(dados, intervalo_anos, pais_escolhido, rendimento_escolhido)
