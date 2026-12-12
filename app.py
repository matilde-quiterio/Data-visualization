import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from pathlib import Path

BASE = Path(__file__).parent
CAMINHO_DADOS = BASE / "health_indicators.csv"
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
    if CAMINHO_DADOS.suffix == ".parquet":
        df = pd.read_parquet(CAMINHO_DADOS)
    else:
        df = pd.read_csv(CAMINHO_DADOS)

    df['country_name'] = df['country_name'].astype("string").str.strip()
    df['income_level'] = df['income_level'].astype("string").str.strip()
    return df

dados = carregar_dados()

                                # --- BARRA LATERAL (FILTROS) ---
st.sidebar.header("Filtros Globais")

                                # --- Filtros ---

# Filtro de País 
lista_paises = ["Todos"] + sorted(dados['country_name'].unique())
pais_escolhido = st.sidebar.selectbox("Selecione o País:", options=lista_paises)


# Filtro de Ano Único (para as Perguntas 2 e 3)
lista_anos = sorted(int(a) for a in dados["year"].dropna().unique())
indice_ano_padrao = lista_anos.index(2023) if 2023 in lista_anos else len(lista_anos) - 1
ano_selecionado = st.sidebar.selectbox(
    "Selecione o Ano",
    options=lista_anos,
    index=indice_ano_padrao,
)


# construção do filtro de REGIÃO
# Tradução comum das regiões para português
traducao_regioes_barra = {
    "East Asia & Pacific": "Ásia Oriental e Pacífico",
    "Europe & Central Asia": "Europa e Ásia Central",
    "Latin America & Caribbean": "América Latina e Caraíbas",
    "Middle East, North Africa, Afghanistan & Pakistan": "Médio Oriente, Norte de África, Afeganistão e Paquistão",
    "North America": "América do Norte",
    "South Asia": "Sul da Ásia",
    "Sub-Saharan Africa": "África Subsaariana",
}

dados["regiao"] = dados["region"].astype("string").str.strip().map(traducao_regioes_barra).fillna(dados["region"].astype("string").str.strip())
lista_regioes = sorted(dados["regiao"].dropna().unique().tolist())

with st.sidebar.popover("Filtrar regiões", use_container_width=True):
    st.caption("As regiões selecionadas filtram os dados regionais do dashboard.")
    regioes_ativas = [
        nome for nome in lista_regioes
        if st.checkbox(nome, value=True, key=f"sidebar_region_{nome}")
    ]


#######################################################################################
#----------------------------------------Conteúdo--------------------------------------


#Cabeçalho Principal do Dashboard
st.title("Análise de Indicadores de saúde")
st.markdown("---")
st.markdown("### Dinâmica da Esperança de Vida e Disparidades Socioeconómicas")


# Filtro de Intervalo de Anos isolado para a Pergunta 1 (aplica-se aos 3 modos)
# Filtro de Intervalo de Anos (para as séries temporais)
anos_min, anos_max = int(dados['year'].min()), int(dados['year'].max())
col_slider_q1, _ = st.columns([1, 1])
with col_slider_q1:
    intervalo_anos = st.slider("Selecione o Intervalo de Anos:", anos_min, anos_max, (anos_min, anos_max)) 


                                # --- Gráficp 1: Seleção de tipo de análise ---
st.markdown("###### Selecione o Tipo de Análise:")


# Criar um seletor de modo em linha
modo_analise = st.radio(
    "Modo de Visualização:",
    options=["Análise por País ou Região (Micro)", "Análise por Grupo de Rendimento (Macro)", "Análise por Género (Feminino e Masculino)"],
    horizontal=True,
    label_visibility="collapsed"
)


# Filtrar o dataframe global com base no intervalo de anos selecionado
dados_filtrados = dados[(dados['year'] >= intervalo_anos[0]) & (dados['year'] <= intervalo_anos[1])]

# OPÇÃO 1: SE O UTILIZADOR ESCOLHER "ANÁLISE POR PAÍS"
# ---------------------------------------------------------------------

if modo_analise == "Análise por País ou Região (Micro)":
    st.subheader("Evolução Temporal Da Esperança Média de Vida (País vs Região vs Média Global)")

    # Tradução das regiões para português
    traducao_regioes_op1 = {
            "East Asia & Pacific": "Ásia Oriental e Pacífico",
            "Europe & Central Asia": "Europa e Ásia Central",
            "Latin America & Caribbean": "América Latina e Caraíbas",
            "Middle East, North Africa, Afghanistan & Pakistan": "Médio Oriente, Norte de África, Afeganistão e Paquistão",
            "North America": "América do Norte",
            "South Asia": "Sul da Ásia",
            "Sub-Saharan Africa": "África Subsaariana",
        }
    df_op1 = dados_filtrados.copy()
    df_op1["regiao_pt"] = df_op1["region"].str.strip().map(traducao_regioes_op1).fillna(df_op1["region"].str.strip())

    # ADICIONADO: Aviso caso o utilizador não tenha selecionado um país específico na barra lateral
    if pais_escolhido == "Todos":
        st.warning("⚠️ **Aviso:** Por favor, selecione um país específico nos filtros da barra lateral para visualizar a análise detalhada por país.")

        #Filtrar as linhas das regiões pelas regioes_ativas da barra lateral
        df_op1_regioes = df_op1[df_op1["regiao_pt"].isin(regioes_ativas)]
        if df_op1_regioes.empty:
            st.info("Nenhuma região selecionada no filtro da barra lateral.")
        else:

            evolucao_regioes = (
                        df_op1_regioes.dropna(subset=["regiao_pt", "life_expectancy"])
                        .groupby(["year", "regiao_pt"], as_index=False)["life_expectancy"]
                        .mean()
                        .rename(columns={"life_expectancy": "esperanca_vida", "regiao_pt": "metrica"})
                        .sort_values(["metrica", "year"])
                    )
            
            fig1 = px.line(
                        evolucao_regioes,
                        x="year",
                        y="esperanca_vida",
                        color="metrica",
                        markers=True,
                        labels={
                            "year": "Ano",
                            "esperanca_vida": "Esperança Média de Vida (Anos)",
                            "metrica": "Região / Continente",
                        },
                        title="Evolução Temporal da Esperança Média de Vida por Região / Continente",
                    )
            fig1.update_layout(
                xaxis=dict(tickmode="linear", tick0=2000, dtick=5, tickangle=0, showgrid=True, gridcolor="rgba(0,0,0,0.1)"),
                yaxis=dict(showgrid=True, gridcolor="rgba(0,0,0,0.1)"),
                plot_bgcolor="white",
                title_font=dict(size=16, family="Arial", color="#2c3e50"),
                hovermode="x unified",
                legend_title_text="Região / Continente",
                margin=dict(t=60, b=50, l=50, r=50),
            )
            fig1.update_traces(
                hovertemplate="<b>Ano:</b> %{x}<br><b>Esperança de Vida:</b> %{y:.2f} anos<extra></extra>",
                line=dict(width=2.5),
                marker=dict(size=6),
            )
            st.plotly_chart(fig1, use_container_width=True)  

    else:
        df_pais = df_op1[df_op1["country_name"] == pais_escolhido].sort_values("year").copy()

        # Identificar a região do país selecionado
        regioes_encontradas = df_pais["regiao_pt"].dropna().unique()
        regiao_pais = regioes_encontradas[0] if len(regioes_encontradas) > 0 else "Região não disponível"
        nome_serie_regiao = f"Média Regional ({regiao_pais})"

        #Série do país (média populacional)
        df_pais_dados = df_pais[["year", "life_expectancy"]].copy()
        df_pais_dados["metrica"] = f"{pais_escolhido} (Média Populacional)"
        df_pais_dados.rename(columns={"life_expectancy": "esperanca_vida"}, inplace=True)


        # Evolução média anual da região do país selecionado
        df_regiao_pais = df_op1[
            (df_op1["regiao_pt"] == regiao_pais) & (df_op1["regiao_pt"].isin(regioes_ativas))
        ]
        media_regiao_anual = (
            df_regiao_pais
            .groupby("year", as_index=False)["life_expectancy"]
            .mean()
            .rename(columns={"life_expectancy": "esperanca_vida"})
        )
        media_regiao_anual = media_regiao_anual[media_regiao_anual["year"].isin(df_pais["year"])].copy()
        media_regiao_anual["metrica"] = nome_serie_regiao

        # Evolução média anual global
        media_global_anual = (
            df_op1.groupby("year", as_index=False)["life_expectancy"]
            .mean()
            .rename(columns={"life_expectancy": "esperanca_vida"})
        )
        media_global_anual = media_global_anual[media_global_anual["year"].isin(df_pais["year"])].copy()
        media_global_anual["metrica"] = "Média Global"

        df_comparacao = pd.concat(
            [df_pais_dados, 
             media_regiao_anual[["year", "metrica", "esperanca_vida"]],
              media_global_anual[["year", "metrica", "esperanca_vida"]]],
            ignore_index=True,
        )

    # Construção do Gráfico 1
        fig1 = px.line(
            df_comparacao, x='year', y='esperanca_vida', color='metrica', markers=True,
            labels={'year': 'Ano', 'esperanca_vida': 'Esperança Média de Vida (Anos)', 'metrica': 'Série Analítica'},
            title=f"Evolução Anual da Esperança de Vida: {pais_escolhido} vs Média Global"
        )

        fig1.update_layout(
                xaxis=dict(tickmode='linear', tick0=2000, dtick=5, tickangle=0, showgrid=True, gridcolor='rgba(0,0,0,0.1)'),
                yaxis=dict(showgrid=True, gridcolor='rgba(0,0,0,0.1)'),
                plot_bgcolor='white',
                title_font=dict(size=16, family='Arial', color='#2c3e50'),
                hovermode='x unified',
                legend_title_text='Legenda',
                margin=dict(t=60, b=50, l=50, r=50)
            )

        # Dicionário de cores 
        cores_linhas_pais = {
            f"{pais_escolhido} (Média Populacional)": "#000000",
            nome_serie_regiao: "#2a9d8f",
            "Média Global": "#95a5a6"                         
        }

        fig1.update_traces(hovertemplate='<b>Ano:</b> %{x}<br><b>Esperança de Vida:</b> %{y:.2f} anos<extra></extra>')

        fig1.for_each_trace(lambda trace: trace.update(
            line=dict(
                width=3 if '(Média Populacional)' in trace.name or pais_escolhido == "Todos" else 2.5, 
                color=cores_linhas_pais.get(trace.name, '#2c3e50')
            ),
            marker=dict(size=6, color=cores_linhas_pais.get(trace.name, '#2c3e50'))
        ))



        st.plotly_chart(fig1, use_container_width=True)


# OPÇÃO 2: SE O UTILIZADOR ESCOLHER "ANÁLISE POR GRUPO DE RENDIMENTO (MACRO)"
# ---------------------------------------------------------------------

elif modo_analise == "Análise por Grupo de Rendimento (Macro)":
    st.subheader("Perspetiva Macroeconómica: O País no seu Contexto de Rendimento")
    
    # Filtro de Grupo de Rendimento aplicado só neste gráfico
    lista_rendimentos = ["Todos"] + sorted(dados["income_level"].dropna().unique())
    rendimento_escolhido = st.selectbox("Selecione o Grupo de Rendimento:",
        options=lista_rendimentos,key="rendimento_q1_macro")


    if rendimento_escolhido != "Todos":
        df_macro = dados_filtrados[dados_filtrados['income_level'] == rendimento_escolhido]
    else:
        df_macro = dados_filtrados

    ordem_rendimento = ['Low income', 'Lower middle income', 'Upper middle income', 'High income']
    evolucao_rendimento = df_macro.groupby(['year', 'income_level'])['life_expectancy'].mean().reset_index()


    fig2 = px.line(
        evolucao_rendimento, x='year', y='life_expectancy', color='income_level',
        category_orders={'income_level': ordem_rendimento}, markers=True,
        labels={'year': 'Ano', 'life_expectancy': 'Esperança Média de Vida (Anos)', 'income_level': 'Grupo de Rendimento'},
        title='Evolução da Esperança de Vida: Grupos de Rendimento vs País Selecionado'
    )

    # Se estiver um país selecionado na sidebar (diferente de "Todos") podemos cruzar essa informação

    if pais_escolhido != "Todos":
        #descobrir a que grupo pertence o país selecionado
        pais_info = dados_filtrados[dados_filtrados['country_name'] == pais_escolhido]
        if not pais_info.empty:
            grupo_do_pais = pais_info['income_level'].iloc[0]
            #criar a serie de dados específica para o país
            df_pais_macro = pais_info[['year', 'life_expectancy']].copy()
            df_pais_macro.rename(columns={'life_expectancy': 'esperanca_vida'}, inplace=True)


            st.info(f"**Contexto Económico:** O país selecionado (**{pais_escolhido}**) pertence ao grupo de rendimento **'{grupo_do_pais}'**.")


        # Adicionar a linha do país ao gráfico existente
        fig2.add_scatter(
            x=df_pais_macro['year'],
            y=df_pais_macro['esperanca_vida'],
            mode='lines+markers',
            name=f'{pais_escolhido} (País Selecionado)',
            line=dict(color='black', width=3, dash='dash') # Linha preta a tracejado para destacar
        )

    fig2.update_layout(
        xaxis=dict(tickmode='linear', tick0=2000, dtick=5, tickangle=0, showgrid=True, gridcolor='rgba(0,0,0,0.1)'),
        yaxis=dict(showgrid=True, gridcolor='rgba(0,0,0,0.1)'),
        plot_bgcolor='white',
        title_font=dict(size=16, family='Arial', color='#2c3e50'),
        hovermode='x unified',
        legend_title_text='Legenda',
        margin=dict(t=60, b=50, l=50, r=50)
    )


    st.plotly_chart(fig2, use_container_width=True)



# OPÇÃO 3: SE O UTILIZADOR ESCOLHER "ANÁLISE POR GÉNERO (FEMININO E MASCULINO)"
# ---------------------------------------------------------------------

else:
    st.subheader("Análise Comparativa por Género (Feminino vs Masculino)")

    if pais_escolhido == "Todos":
        # Se estiver em "Todos", calcula a média global para feminino e masculino
        df_genero_global = dados_filtrados.groupby('year')[['life_expectancy_female', 'life_expectancy_male', 'life_expectancy']].mean().reset_index()
        df_genero_melted = df_genero_global.melt(
            id_vars=['year'],
            value_vars=['life_expectancy_female', 'life_expectancy_male', 'life_expectancy'],
            var_name='metrica', value_name='esperanca_vida'
        )
        df_genero_melted['metrica'] = df_genero_melted['metrica'].map({
            'life_expectancy_female': 'Média Global (Feminino)',
            'life_expectancy_male': 'Média Global (Masculino)',
            'life_expectancy': 'Média Global (Total)'
        })
        titulo_genero = "Evolução Global da Esperança de Vida por Género"
    else:
        # Se tiver um país selecionado, mostra os dados desse país por género e media populacioonal
        df_pais = dados_filtrados[dados_filtrados['country_name'] == pais_escolhido].sort_values('year').copy()
        df_genero_melted = df_pais.melt(
            id_vars=['year', 'country_name'],
            value_vars=['life_expectancy_female', 'life_expectancy_male', 'life_expectancy'],
            var_name='metrica', value_name='esperanca_vida'
        )
        df_genero_melted['metrica'] = df_genero_melted['metrica'].map({
            'life_expectancy_female': f'{pais_escolhido} (Feminino)',
            'life_expectancy_male': f'{pais_escolhido} (Masculino)',
            'life_expectancy': f'{pais_escolhido} (Média Populacional)'
        })
        titulo_genero = f'Evolução por Género em {pais_escolhido}'

    fig3 = px.line(
        df_genero_melted, x='year', y='esperanca_vida', color='metrica', markers=True,
        labels={'year': 'Ano', 'esperanca_vida': 'Esperança Média de Vida (Anos)', 'metrica': 'Género'},
        title=titulo_genero
    )
    fig3.update_layout(
        xaxis=dict(tickmode='linear', tick0=2000, dtick=5, tickangle=0, showgrid=True, gridcolor='rgba(0,0,0,0.1)'),
        yaxis=dict(showgrid=True, gridcolor='rgba(0,0,0,0.1)'),
        plot_bgcolor='white',
        title_font=dict(size=16, family='Arial', color='#2c3e50'),
        hovermode='x unified',
        legend_title_text='Legenda',
        margin=dict(t=60, b=50, l=50, r=50)
    )

    cores_linhas_genero = {
        f'{pais_escolhido} (Feminino)': '#E87EA1',          
        f'{pais_escolhido} (Masculino)': '#85C1E9',    
        f'{pais_escolhido} (Média Populacional)': '#2c3e50' ,  
        'Média Global (Feminino)': '#E87EA1',              
        'Média Global (Masculino)': '#85C1E9',     
        'Média Global (Total)': '#2c3e50'          
    }

    fig3.update_traces(hovertemplate='<b>Ano:</b> %{x}<br><b>Esperança de Vida:</b> %{y:.2f} anos<extra></extra>')

    fig3.for_each_trace(lambda trace: trace.update(
        line=dict(width=3 if 'Média Populacional' in trace.name or '(Total)' in trace.name else 2.5,color=cores_linhas_genero.get(trace.name, '#2c3e50')),
        marker=dict(size=6, color=cores_linhas_genero.get(trace.name, '#2c3e50'))
    ))
    
    st.plotly_chart(fig3, use_container_width=True)


##########################################################################################################################################################################
#--------------------------------------------------------------------Pergunta 2-------------------------------------------------------------------------------------------
st.markdown("---")
st.markdown("### Desenvolvimento Económico, Recursos Importantes para Saúde e Esperança de Vida")

# Tradução dos nomes das regiões para ficarem em português na legenda
traducao_regioes = {
    "East Asia & Pacific": "Ásia Oriental e Pacífico",
    "Europe & Central Asia": "Europa e Ásia Central",
    "Latin America & Caribbean": "América Latina e Caraíbas",
    "Middle East, North Africa, Afghanistan & Pakistan": "Médio Oriente, Norte de África, Afeganistão e Paquistão",
    "North America": "América do Norte",
    "South Asia": "Sul da Ásia",
    "Sub-Saharan Africa": "África Subsaariana",
}
dados["regiao"] = dados["region"].str.strip().map(traducao_regioes)

#DataFrame da Pergunta 2 filtrado pelas regiões ativas na barra lateral
dados_q2 = dados[dados["regiao"].isin(regioes_ativas)].copy()


#Escalões do Pib usados para a resposta à subpergunta 1 e 3
limites_pib = [0, 1000, 2000, 4000, 8000, 16000, 32000, 64000, np.inf]
nomes_escaloes = ["até 1 000", "1 000–2 000", "2 000–4 000", "4 000–8 000",
                  "8 000–16 000", "16 000–32 000", "32 000–64 000", "mais de 64 000"]

#Vamos ter uma tab por subpergunta nesta parte da pergunta 2
aba_pib, aba_recursos, aba_regra = st.tabs(["PIB e Esperança de Vida", "Recursos de Saúde", "Países que fogem à regra"])

# SUBPERGUNTA 1: PIB E A ESPERANÇA DE VIDA
with aba_pib:
    st.subheader("Um aumento do PIB per capita tem o mesmo efeito em países pobres e ricos?")
    #Os nossos controlos:
     # Controlos: o ano muda os dados, a escala logarítmica muda só a representação

    escala_log = st.checkbox("Escala logarítmica no PIB", value=True, key="log_pib")
    # Países no ano escolhido na sidebar e sem os missing values

    dados_ano = dados_q2[dados_q2["year"] == ano_selecionado].dropna(subset=["gdp_per_capita", "life_expectancy"]).copy()
    n_total = dados_q2[dados_q2["year"] == ano_selecionado]["country_name"].nunique()

    if dados_ano.empty:
        st.warning(f"Não há dados de PIB per capita em {ano_selecionado}. Escolhe outro ano :'()")
    else:
         # Escalões do PIB e resumo por escalão
        dados_ano["escalao_pib"] = pd.cut(dados_ano["gdp_per_capita"], bins=limites_pib, labels=nomes_escaloes)
        resumo = dados_ano.groupby("escalao_pib", observed=True).agg(
            n_paises=("country_name", "size"),
            pib_mediano=("gdp_per_capita", "median"),
            esperanca_media=("life_expectancy", "mean"),
        ).reset_index()
        resumo["ganho_anos"] = resumo["esperanca_media"].diff()

         # Scatter
        fig_pib = px.scatter(
            dados_ano,
            x="gdp_per_capita",
            y="life_expectancy",
            color="regiao",
            hover_name="country_name",
            hover_data={"gdp_per_capita": ":,.0f", "life_expectancy": ":.1f", "regiao": False},
            log_x=escala_log,
            labels={
                "gdp_per_capita": "PIB per capita (USD)",
                "life_expectancy": "Esperança de vida (anos)",
                "regiao": "Região",
            },
            title=f"PIB per capita e esperança de vida em {ano_selecionado} ({len(dados_ano)} de {n_total} países com dados)",
        )
         # Linha preta: esperança de vida média em cada escalão de PIB
        fig_pib.add_trace(go.Scatter(
            x=resumo["pib_mediano"],
            y=resumo["esperanca_media"],
            text=resumo["escalao_pib"],
            mode="lines+markers",
            name="Média por escalão de PIB",
            line={"color": "black", "width": 2},
            marker={"symbol": "diamond", "color": "black", "size": 9},
            hovertemplate="Escalão: %{text} USD<br>Esperança de vida média: %{y:.1f} anos<extra></extra>",
        ))
        # Colocamos um círculo preto à volta do país selecionado na barra lateral
        if pais_escolhido != "Todos":
            pais_ano = dados_ano[dados_ano["country_name"] == pais_escolhido]
            if not pais_ano.empty:
                fig_pib.add_trace(go.Scatter(
                    x=pais_ano["gdp_per_capita"],
                    y=pais_ano["life_expectancy"],
                    text=pais_ano["country_name"],
                    mode="markers",
                    name="País selecionado",
                    marker={"symbol": "circle-open", "color": "black", "size": 13, "line": {"width": 2}},
                    hovertemplate="%{text}<br>Esperança de vida: %{y:.1f} anos<extra>Selecionado</extra>",
                ))
         # Gráfico de barras
        ganhos = resumo.dropna(subset=["ganho_anos"])
        fig_ganhos = px.bar(
            ganhos,
            x="escalao_pib",
            y="ganho_anos",
            category_orders={"escalao_pib": nomes_escaloes},
            custom_data=["n_paises", "esperanca_media"],
            labels={
                "escalao_pib": "Escalão de PIB per capita (USD)",
                "ganho_anos": "Anos ganhos face ao escalão anterior",
            },
            title=f"Quantos anos de vida se ganham cada vez que o PIB duplica? ({ano_selecionado})",
        )
        fig_ganhos.update_traces(
            hovertemplate="Escalão: %{x} USD<br>Ganho: %{y:.1f} anos<br>Esperança de vida média: %{customdata[1]:.1f} anos<br>Países no escalão: %{customdata[0]}<extra></extra>"
        )
        fig_ganhos.update_yaxes(rangemode="tozero")

        # Os dois gráficos lado a lado
        esquerda, direita = st.columns(2)
        with esquerda:
            st.plotly_chart(fig_pib, width="stretch")
        with direita:
            st.plotly_chart(fig_ganhos, width="stretch")
        st.caption("Passa o rato por cima de um ponto para ver o país, ou de um losango para ver o seu escalão. Usa o zoom para aproximar. Clicar numa região na legenda esconde-a só neste gráfico. Duplo clique para voltar à visão geral.")

# SUBPERGUNTA 2: RECURSOS IMPORTANTES EM SAÚDE E ESPERANÇA DE VIDA

with aba_recursos:
    st.subheader("Que recursos de saúde estão mais associados à esperança de vida?")



    # Nomes em português
    recursos = {
        "physicians_per_1000": "Médicos por 1 000 habitantes",
        "nurses_per_1000": "Enfermeiros por 1 000 habitantes",
        "hospital_beds_per_1000": "Camas de hospital por 1 000 habitantes",
        "immunization_measles": "Vacinação contra o sarampo (% de crianças)",
    }

    # Países no ano escolhido
    dados_recursos = dados_q2[dados_q2["year"] == ano_selecionado].copy()
    n_total_recursos = dados_recursos["country_name"].nunique()

     # Formato longo: uma linha por país e por recurso
    recursos_longo = dados_recursos.melt(
        id_vars=["country_name", "regiao", "life_expectancy"],
        value_vars=list(recursos),
        var_name="recurso",
        value_name="valor",
    )
    recursos_longo = recursos_longo.dropna(subset=["valor"])

    if recursos_longo.empty:
        st.warning(f"Não há dados de recursos de saúde em {ano_selecionado}. Escolhe outro ano :'(")
    else:
        # Número de países com dados
        n_paises = recursos_longo.groupby("recurso")["country_name"].count()

        # Título de gráfico (<br> muda de linha)
        nomes_paineis = {
            "physicians_per_1000": f"Médicos<br>por 1 000 habitantes<br>({n_paises.get('physicians_per_1000', 0)} de {n_total_recursos} países)",
            "nurses_per_1000": f"Enfermeiros<br>por 1 000 habitantes<br>({n_paises.get('nurses_per_1000', 0)} de {n_total_recursos} países)",
            "hospital_beds_per_1000": f"Camas de hospital<br>por 1 000 habitantes<br>({n_paises.get('hospital_beds_per_1000', 0)} de {n_total_recursos} países)",
            "immunization_measles": f"Vacinação contra o sarampo<br>(% de crianças)<br>({n_paises.get('immunization_measles', 0)} de {n_total_recursos} países)",
        }
        recursos_longo["recurso"] = recursos_longo["recurso"].map(nomes_paineis)

        # Small multiples
        fig_recursos = px.scatter(
            recursos_longo,
            x="valor",
            y="life_expectancy",
            color="regiao",
            facet_col="recurso",
            category_orders={"recurso": list(nomes_paineis.values())},
            hover_name="country_name",
            hover_data={"valor": ":.1f", "life_expectancy": ":.1f", "regiao": False},
            log_x=True,
            labels={"valor": "Valor do recurso", "life_expectancy": "Esperança de vida (anos)", "regiao": "Região", "recurso": ""},
            title=f"Recursos de saúde e esperança de vida em {ano_selecionado}",
        )
        fig_recursos.update_xaxes(matches=None, showticklabels=True, title_text="")
        fig_recursos.for_each_annotation(lambda a: a.update(text=a.text.replace("=", "")))
        fig_recursos.update_layout(
            margin=dict(t=150),
            legend=dict(orientation="h", yanchor="top", y=-0.25, x=0),
        )
        st.plotly_chart(fig_recursos, width="stretch")
        st.caption("Passa o rato por cima de um ponto para ver o país e os valores. Clicar numa região na legenda esconde-a nos quatro gráficos.")

          # Correlação de Spearman de cada recurso com a esperança de vida
        colunas_corr = ["life_expectancy"] + list(recursos)
        correlacao = dados_recursos[colunas_corr].corr(method="spearman")["life_expectancy"]
        corr_recursos = correlacao.drop("life_expectancy").rename(recursos).reset_index()
        corr_recursos.columns = ["recurso", "correlacao"]
        corr_recursos = corr_recursos.dropna().sort_values("correlacao", ascending=False)

        fig_corr = px.bar(
            corr_recursos,
            x="recurso",
            y="correlacao",
            category_orders={"recurso": corr_recursos["recurso"].tolist()},
            labels={"recurso": "Recurso de saúde", "correlacao": "Correlação com a esperança de vida"},
            title=f"Que recurso está mais associado à esperança de vida? ({ano_selecionado})",
        )
        fig_corr.update_yaxes(range=[0, 1])
        st.plotly_chart(fig_corr, width="stretch")
        st.caption(" Quando a correlação está perto de 1, a esperança de vida sobe quando o recurso aumenta. Perto de 0, não há relação.")

# SUBPERGUNTA 3: PAÍSES QUE FOGEM À REGRA
with aba_regra:
    st.subheader("Que países vivem mais ou menos do que seria de esperar?")



    # Países do ano escolhido, sem missing values
    dados_regra = dados_q2[dados_q2["year"] == ano_selecionado].dropna(subset=["gdp_per_capita", "life_expectancy"]).copy()
    n_total_regra = dados_q2[dados_q2["year"] == ano_selecionado]["country_name"].nunique()

    if dados_regra.empty:
        st.warning(f"Não há dados de PIB per capita em {ano_selecionado}. Escolhe outro ano :'(")
    else:
        # Esperança de vida esperada para cada escalão
        dados_regra["escalao_pib"] = pd.cut(dados_regra["gdp_per_capita"], bins=limites_pib, labels=nomes_escaloes)
        dados_regra["esperanca_esperada"] = dados_regra.groupby("escalao_pib", observed=True)["life_expectancy"].transform("mean")
        dados_regra["diferenca"] = dados_regra["life_expectancy"] - dados_regra["esperanca_esperada"]

        # O esperado
        resumo_regra = dados_regra.groupby("escalao_pib", observed=True).agg(
            pib_mediano=("gdp_per_capita", "median"),
            esperanca_media=("life_expectancy", "mean"),
        ).reset_index()

        # Os 5 países mais acima e os 5 mais abaixo do esperado
        acima = dados_regra.nlargest(5, "diferenca")
        abaixo = dados_regra.nsmallest(5, "diferenca")

        # Gráfico de barras
        destaque = pd.concat([acima, abaixo]).sort_values("diferenca", ascending=False).copy()
        destaque["grupo"] = np.where(destaque["diferenca"] > 0, "Acima do esperado", "Abaixo do esperado")

        fig_diferenca = px.bar(
            destaque,
            x="country_name",
            y="diferenca",
            color="grupo",
            category_orders={"country_name": destaque["country_name"].tolist()},
            color_discrete_map={"Acima do esperado": "green", "Abaixo do esperado": "red"},
            custom_data=["life_expectancy", "esperanca_esperada", "escalao_pib"],
            labels={"country_name": "País", "diferenca": "Diferença face ao esperado (anos)", "grupo": ""},
            title=f"Países que vivem mais ou menos do que o esperado ({ano_selecionado})",
        )
        fig_diferenca.update_traces(
            hovertemplate="%{x}<br>Esperança de vida: %{customdata[0]:.1f} anos<br>Esperado (média do escalão %{customdata[2]} USD): %{customdata[1]:.1f} anos<br>Diferença: %{y:.1f} anos<extra></extra>"
        )

        # Scatter com os outros a cinzento
        dados_regra["destaque"] = "Outros países"
        dados_regra.loc[acima.index, "destaque"] = "Acima do esperado"
        dados_regra.loc[abaixo.index, "destaque"] = "Abaixo do esperado"

        fig_regra = px.scatter(
            dados_regra,
            x="gdp_per_capita",
            y="life_expectancy",
            color="destaque",
            category_orders={"destaque": ["Acima do esperado", "Abaixo do esperado", "Outros países"]},
            color_discrete_map={"Acima do esperado": "green", "Abaixo do esperado": "red", "Outros países": "lightgrey"},
            hover_name="country_name",
            hover_data={"gdp_per_capita": ":,.0f", "life_expectancy": ":.1f", "esperanca_esperada": ":.1f",
                        "diferenca": ":.1f", "regiao": True, "destaque": False},
            log_x=True,
            labels={
                "gdp_per_capita": "PIB per capita (USD, escala logarítmica)",
                "life_expectancy": "Esperança de vida (anos)",
                "esperanca_esperada": "Esperança de vida esperada (anos)",
                "diferenca": "Diferença face ao esperado (anos)",
                "regiao": "Região",
                "destaque": "",
            },
            title=f"Onde ficam os países que fogem à regra ({ano_selecionado}, {len(dados_regra)} de {n_total_regra} países com dados)",
        )
        fig_regra.add_trace(go.Scatter(
            x=resumo_regra["pib_mediano"],
            y=resumo_regra["esperanca_media"],
            text=resumo_regra["escalao_pib"],
            mode="lines+markers",
            name="Média por escalão de PIB (esperado)",
            line={"color": "black", "width": 2},
            marker={"symbol": "diamond", "color": "black", "size": 9},
            hovertemplate="Escalão: %{text} USD<br>Esperança de vida esperada: %{y:.1f} anos<extra></extra>",
        ))

        # Os dois gráficos lado a lado
        esquerda, direita = st.columns(2)
        with esquerda:
            st.plotly_chart(fig_diferenca, width="stretch")
        with direita:
            st.plotly_chart(fig_regra, width="stretch")
        st.caption("Passa o rato por cima de uma barra ou de um ponto para ver a esperança de vida real, a esperada e a diferença.")

# ---------------------------------------------------------------------
# PERGUNTA 3 — MORTALIDADE E PADRÕES GEOGRÁFICOS
# ---------------------------------------------------------------------
# O modelo de referência é treinado apenas com dados completos de 2023.
# Os filtros alteram a visualização, nunca o ajuste do StandardScaler/K-Means.

st.markdown('---')
st.markdown('### Mortalidade e Padrões Geográficos')

TRADUCAO_REGIOES_Q3 = {
    'East Asia & Pacific': 'Ásia Oriental e Pacífico',
    'Europe & Central Asia': 'Europa e Ásia Central',
    'Latin America & Caribbean': 'América Latina e Caraíbas',
    'Middle East, North Africa, Afghanistan & Pakistan': 'Médio Oriente, Norte de África, Afeganistão e Paquistão',
    'North America': 'América do Norte',
    'South Asia': 'Sul da Ásia',
    'Sub-Saharan Africa': 'África Subsaariana',
}
PERFIS_Q3 = ['Mortalidade reduzida', 'Intermédio', 'Mortalidade elevada']
CORES_Q3 = {
    'Mortalidade reduzida': '#5b8fd1',
    'Intermédio': '#66c2a5',
    'Mortalidade elevada': '#a6d854',
}
INDICADORES_Q3 = ['life_expectancy', 'under5_mortality', 'maternal_mortality']
UNIDADES_Q3 = {
    'under5_mortality': 'Óbitos por 1 000 nados-vivos',
    'maternal_mortality': 'Óbitos por 100 000 nados-vivos',
}

# Limpeza específica da Q3: não altera o DataFrame nem as outras perguntas.
dados_q3 = dados.copy()
dados_q3['region'] = dados_q3['region'].astype('string').str.strip()
dados_q3['country_code'] = dados_q3['country_code'].astype('string').str.strip()
dados_q3['regiao_q3'] = (
    dados_q3['region'].map(TRADUCAO_REGIOES_Q3).fillna(dados_q3['region'])
)

@st.cache_resource(show_spinner=False)
def treinar_referencia_q3(dados_referencia):
    """Treina em 2023 e devolve scaler, K-Means e mapeamento estável dos perfis."""
    base = dados_referencia.dropna(subset=INDICADORES_Q3).copy()
    scaler_ref = StandardScaler()
    valores_ref = scaler_ref.fit_transform(base[INDICADORES_Q3])
    kmeans_ref = KMeans(n_clusters=3, random_state=42, n_init=10)
    base['_cluster_ref'] = kmeans_ref.fit_predict(valores_ref)
    ordem = (
        base.groupby('_cluster_ref')['under5_mortality']
        .median().sort_values().index.tolist()
    )
    mapeamento = dict(zip(ordem, PERFIS_Q3))
    base['perfil_saude'] = base['_cluster_ref'].map(mapeamento)
    return scaler_ref, kmeans_ref, mapeamento, base

referencia_q3 = dados_q3.loc[dados_q3['year'] == 2023].copy()
scaler_q3, modelo_q3, mapa_perfis_q3, base_ref_q3 = treinar_referencia_q3(referencia_q3)

# Um ano para toda a Pergunta 3.

ano_q3 = ano_selecionado

base_ano_q3 = dados_q3.loc[dados_q3['year'] == ano_q3].copy()
base_visivel_q3 = base_ano_q3[base_ano_q3['regiao_q3'].isin(regioes_ativas)].copy()

st.caption(
    f'Dados de {ano_q3} · Referência dos clusters: 2023 · '
    'O ano selecionado na barra lateral é respeitado. '
    'Um país selecionado na barra lateral é destacado, sem ocultar os restantes.'
)
if not regioes_ativas:
    st.info('Nenhuma região selecionada. filtro da barra lateral para escolher pelo menos uma.')
if base_visivel_q3.empty:
    st.info('Não existem países para a combinação atual de filtros.')


def destacar_pais_q3(figura, dataframe, x, y):
    """Sobrepõe um símbolo ao país globalmente selecionado, sem remover comparações."""
    if pais_escolhido == 'Todos':
        return
    escolhido = dataframe.loc[dataframe['country_name'] == pais_escolhido].dropna(subset=[x, y])
    if escolhido.empty:
        return
    figura.add_trace(go.Scatter(
        x=escolhido[x], y=escolhido[y], text=escolhido['country_name'],
        mode='markers', name='País selecionado',
        marker=dict(symbol='circle-open', color='#facc15', size=18, line=dict(width=3)),
        hovertemplate='<b>%{text}</b><br>País selecionado<extra></extra>',
    ))


def contorno_pais_q3(figura, dataframe):
    """Contorno amarelo no país selecionado, se estiver nos dados do mapa."""
    if pais_escolhido == 'Todos':
        return
    escolhido = dataframe.loc[dataframe['country_name'] == pais_escolhido]
    if escolhido.empty:
        return
    figura.add_trace(go.Choropleth(
        locations=escolhido['country_code'], locationmode='ISO-3',
        z=[1] * len(escolhido),
        colorscale=[[0, 'rgba(0,0,0,0)'], [1, 'rgba(0,0,0,0)']],
        showscale=False, marker_line_color='#facc15', marker_line_width=3,
        hoverinfo='skip', showlegend=False,
    ))


def estilo_mapa_q3(figura, altura=450, legenda=False):
    figura.update_layout(
        geo=dict(
            showframe=False, showcoastlines=True, showcountries=True,
            showland=True, landcolor='#414752',
            bgcolor='rgba(0,0,0,0)', projection_type='natural earth',
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        height=altura, margin=dict(l=0, r=0, t=35, b=55),
    )
    if legenda:
        figura.update_layout(legend=dict(
            title='Perfil de saúde', orientation='h',
            x=0.5, xanchor='center', y=-0.08,
        ))


aba_mortalidade, aba_regioes, aba_clusters = st.tabs([
    'Mortalidade Geral',
    'Mortalidade Infantil e Materna',
    'Perfis de Saúde (Clustering)',
])

# ----------------------- SUBPERGUNTA 1 -----------------------
with aba_mortalidade:
    st.subheader('Esperança de vida e mortalidade geral')
    st.write('Países com maior esperança de vida têm sempre menor taxa bruta de mortalidade?')
    df_mortalidade_q3 = base_visivel_q3.dropna(subset=['life_expectancy', 'death_rate']).copy()

    if df_mortalidade_q3.empty:
        st.info('Não existem observações para apresentar com os filtros atuais.')
    else:
        fig_mortalidade_q3 = px.scatter(
            df_mortalidade_q3, x='life_expectancy', y='death_rate',
            color='regiao_q3', hover_name='country_name',
            hover_data={
                'life_expectancy': ':.2f', 'death_rate': ':.2f',
                'regiao_q3': False, 'income_level': True,
            },
            labels={
                'life_expectancy': 'Esperança de vida (anos)',
                'death_rate': 'Taxa bruta de mortalidade (óbitos por 1 000 habitantes)',
                'regiao_q3': 'Região', 'income_level': 'Rendimento',
            }, opacity=0.8,
        )
        destacar_pais_q3(fig_mortalidade_q3, df_mortalidade_q3, 'life_expectancy', 'death_rate')
        fig_mortalidade_q3.update_layout(
            height=490, legend_title_text='Região',
            title=f'Esperança de vida e taxa bruta de mortalidade — {ano_q3}',
        )
        st.plotly_chart(fig_mortalidade_q3, width='stretch')
        st.caption(
            f'{len(df_mortalidade_q3)} países/territórios com dados. '
            'A taxa bruta de mortalidade não é ajustada à idade: '
            'um valor elevado não implica necessariamente baixa esperança de vida.'
        )
        st.info(
            '**Leitura:** países com esperança de vida elevada também podem apresentar '
            'taxas brutas de mortalidade elevadas. O envelhecimento é uma hipótese '
            'explicativa, não testada com dados de estrutura etária nesta análise.'
        )

# ----------------------- SUBPERGUNTA 2 -----------------------
with aba_regioes:
    st.subheader('Distribuição geográfica da mortalidade')
    st.write('Em que regiões se concentram os valores mais altos e mais baixos de mortalidade infantil e materna?')
    escolhas_indicador = {
        'Mortalidade de menores de 5 anos': 'under5_mortality',
        'Mortalidade materna': 'maternal_mortality',
    }
    indicador_texto_q3 = st.radio(
        'Indicador', list(escolhas_indicador), horizontal=True,
        key='q3_indicador_mortalidade',
    )
    indicador_q3 = escolhas_indicador[indicador_texto_q3]
    df_mapa_q3 = base_visivel_q3.dropna(subset=[indicador_q3, 'country_code']).copy()
    n_ano_q3 = int(base_ano_q3[indicador_q3].notna().sum())

    st.caption(
        f'{len(df_mapa_q3)} países/territórios visíveis; {n_ano_q3} com dados '
        f'deste indicador em {ano_q3}, antes dos filtros de região e rendimento.'
    )

    if df_mapa_q3.empty:
        st.info('Não existem dados deste indicador com os filtros atuais.')
    else:
        # Em vista compacta, o eixo e os hovers mantêm a identificação completa.
        abreviacoes_q3 = {
            'Médio Oriente, Norte de África, Afeganistão e Paquistão': 'Médio Oriente / N. África*',
            'América Latina e Caraíbas': 'América Latina / Caraíbas',
            'Ásia Oriental e Pacífico': 'Ásia Oriental / Pacífico',
            'Europa e Ásia Central': 'Europa / Ásia Central',
        }
        df_mapa_q3['regiao_curta_q3'] = df_mapa_q3['regiao_q3'].replace(abreviacoes_q3)
        fig_mapa_mort_q3 = px.choropleth(
            df_mapa_q3, locations='country_code', locationmode='ISO-3',
            color=indicador_q3, hover_name='country_name',
            hover_data={
                indicador_q3: ':.1f', 'regiao_q3': True,
                'country_code': False, 'income_level': True,
            },
            color_continuous_scale='YlOrRd',
            labels={
                indicador_q3: UNIDADES_Q3[indicador_q3],
                'regiao_q3': 'Região', 'income_level': 'Rendimento',
            },
        )
        contorno_pais_q3(fig_mapa_mort_q3, df_mapa_q3)
        estilo_mapa_q3(fig_mapa_mort_q3, altura=455)
        fig_mapa_mort_q3.update_layout(
            coloraxis_colorbar=dict(
                orientation='h', x=0.5, xanchor='center',
                y=-0.14, len=0.82, thickness=12,
                title_text=UNIDADES_Q3[indicador_q3],
            ),
        )

        ordenar_box_q3 = (
            df_mapa_q3.groupby('regiao_curta_q3')[indicador_q3]
            .median().sort_values(ascending=False).index.tolist()
        )
        mostrar_todos_q3 = st.checkbox(
            'Mostrar pontos de todos os países no boxplot', value=False,
            key='q3_boxplot_todos',
        )
        fig_box_q3 = px.box(
            df_mapa_q3, x=indicador_q3, y='regiao_curta_q3',
            color_discrete_sequence=['#5b8fd1'],
            category_orders={'regiao_curta_q3': ordenar_box_q3[::-1]},
            hover_name='country_name', points='all' if mostrar_todos_q3 else 'outliers',
            labels={
                indicador_q3: UNIDADES_Q3[indicador_q3],
                'regiao_curta_q3': 'Região',
            },
        )
        if mostrar_todos_q3:
            fig_box_q3.update_traces(jitter=0.4, pointpos=0)
        fig_box_q3.update_layout(
            height=455, showlegend=False, yaxis_title='',
            margin=dict(l=5, r=5, t=35, b=55),
        )
        fig_box_q3.update_yaxes(automargin=True)
        if pais_escolhido != 'Todos':
            escolhido_box = df_mapa_q3[df_mapa_q3['country_name'] == pais_escolhido]
            if not escolhido_box.empty:
                fig_box_q3.add_trace(go.Scatter(
                    x=escolhido_box[indicador_q3], y=escolhido_box['regiao_curta_q3'],
                    mode='markers', name='País selecionado',
                    marker=dict(symbol='diamond', color='#facc15', size=12, line=dict(width=1)),
                    hovertext=escolhido_box['country_name'], hoverinfo='text',
                ))

        col_mapa_q3, col_box_q3 = st.columns([1, 1], gap='medium')
        with col_mapa_q3:
            st.markdown(f'**Mapa mundial — {indicador_texto_q3} ({ano_q3})**')
            st.plotly_chart(fig_mapa_mort_q3, width='stretch')
            st.caption('Vermelho = valores mais elevados; cinzento = sem dados ou fora da seleção.')
        with col_box_q3:
            st.markdown(f'**Distribuições regionais — {indicador_texto_q3} ({ano_q3})**')
            st.plotly_chart(fig_box_q3, width='stretch')
            st.caption('Mediana ao centro; caixa = 50% central. *Inclui Afeganistão e Paquistão.')

        resumo_regional_q3 = (
            df_mapa_q3.groupby('regiao_q3')[indicador_q3]
            .agg(mediana='median', paises='count').sort_values('mediana', ascending=False)
        )
        with st.expander('Ver medianas e número de países por região'):
            st.dataframe(resumo_regional_q3.round(1), width='stretch')
        if len(resumo_regional_q3) > 1:
            st.info(
                f'**Leitura dos dados visíveis:** maior mediana em '
                f'**{resumo_regional_q3.index[0]}** '
                f'({resumo_regional_q3.iloc[0]["mediana"]:.1f}); menor em '
                f'**{resumo_regional_q3.index[-1]}** '
                f'({resumo_regional_q3.iloc[-1]["mediana"]:.1f}). '
                'São medianas entre países, não taxas populacionais agregadas.'
            )

# ----------------------- SUBPERGUNTA 3 -----------------------
with aba_clusters:
    st.subheader('Perfis de saúde dos países')
    st.write('Que países apresentam indicadores semelhantes e como se distribuem geograficamente?')

    df_clusters_q3 = base_ano_q3.dropna(subset=INDICADORES_Q3).copy()
    if df_clusters_q3.empty:
        st.warning(f'Não há dados completos dos três indicadores em {ano_q3} para classificar os perfis de saúde. Escolhe outro ano na barra lateral (ex.: 2023).')
    else:
        df_clusters_q3['cluster'] = modelo_q3.predict(
            scaler_q3.transform(df_clusters_q3[INDICADORES_Q3])
        )
        df_clusters_q3['perfil_saude'] = df_clusters_q3['cluster'].map(mapa_perfis_q3)

        # Este filtro apenas seleciona perfis já atribuídos pelo modelo de 2023.
        with st.popover('Filtrar perfis de saúde', use_container_width=False):
            perfis_ativos_q3 = [
                perfil for perfil in PERFIS_Q3
                if st.checkbox(perfil, value=True, key=f'q3_perfil_{perfil}')
            ]

        df_clusters_vis_q3 = df_clusters_q3[
            df_clusters_q3['regiao_q3'].isin(regioes_ativas)
            & df_clusters_q3['perfil_saude'].isin(perfis_ativos_q3)
        ].copy()


        n_ref = len(base_ref_q3)
        st.caption(
            f'{len(df_clusters_vis_q3)} países visíveis de {len(df_clusters_q3)} '
            f'classificáveis em {ano_q3}. O K-Means foi ajustado apenas em 2023 '
            f'({n_ref} países, 3 indicadores normalizados, k=3). '
            'O modelo e as fronteiras dos perfis não mudam com os filtros nem com o ano.'
        )
        if pais_escolhido != 'Todos' and pais_escolhido not in df_clusters_vis_q3['country_name'].values:
            st.caption('O país selecionado na barra lateral não pertence à seleção atual ou não tem dados completos.')

        contagens_q3 = df_clusters_vis_q3['perfil_saude'].value_counts()
        metricas_q3 = st.columns(3)
        for coluna_metrica, perfil in zip(metricas_q3, PERFIS_Q3):
            coluna_metrica.metric(perfil, int(contagens_q3.get(perfil, 0)))

        if df_clusters_vis_q3.empty:
            st.info('Sem países para mostrar. Seleciona pelo menos um perfil e uma região.')
        else:
            fig_clusters_q3 = px.scatter(
                df_clusters_vis_q3, x='life_expectancy', y='under5_mortality',
                color='perfil_saude', color_discrete_map=CORES_Q3,
                category_orders={'perfil_saude': PERFIS_Q3},
                hover_name='country_name',
                hover_data={
                    'life_expectancy': ':.2f', 'under5_mortality': ':.2f',
                    'maternal_mortality': ':.2f', 'regiao_q3': True,
                    'income_level': True, 'perfil_saude': False,
                },
                labels={
                    'life_expectancy': 'Esperança de vida (anos)',
                    'under5_mortality': 'Mortalidade de menores de 5 anos (por 1 000 nados-vivos)',
                    'maternal_mortality': 'Mortalidade materna (por 100 000 nados-vivos)',
                    'regiao_q3': 'Região', 'income_level': 'Rendimento',
                    'perfil_saude': 'Perfil de saúde',
                }, opacity=0.82,
            )
            fig_clusters_q3.update_traces(marker=dict(size=9))
            destacar_pais_q3(fig_clusters_q3, df_clusters_vis_q3, 'life_expectancy', 'under5_mortality')
            fig_clusters_q3.update_layout(
                title=f'Perfis de saúde — {ano_q3}', height=485,
                legend_title_text='Perfil de saúde',
            )
            st.plotly_chart(fig_clusters_q3, width='stretch')
            st.caption('Dois indicadores nos eixos; o terceiro (mortalidade materna) aparece ao passar o rato.')

            st.subheader('Distribuição geográfica dos perfis')
            fig_mapa_clusters_q3 = px.choropleth(
                df_clusters_vis_q3, locations='country_code', locationmode='ISO-3',
                color='perfil_saude', color_discrete_map=CORES_Q3,
                category_orders={'perfil_saude': PERFIS_Q3},
                hover_name='country_name',
                hover_data={
                    'regiao_q3': True, 'life_expectancy': ':.2f',
                    'under5_mortality': ':.2f', 'maternal_mortality': ':.2f',
                    'income_level': True, 'country_code': False, 'perfil_saude': False,
                },
                labels={
                    'regiao_q3': 'Região', 'income_level': 'Rendimento',
                    'life_expectancy': 'Esperança de vida (anos)',
                    'under5_mortality': 'Mortalidade infantil (por 1 000 nados-vivos)',
                    'maternal_mortality': 'Mortalidade materna (por 100 000 nados-vivos)',
                    'perfil_saude': 'Perfil de saúde',
                },
            )
            contorno_pais_q3(fig_mapa_clusters_q3, df_clusters_vis_q3)
            estilo_mapa_q3(fig_mapa_clusters_q3, altura=465, legenda=True)
            st.plotly_chart(fig_mapa_clusters_q3, width='stretch')
            st.caption('Cinzento: sem classificação, não representado geograficamente ou fora da seleção.')

        st.subheader('Composição dos perfis por região')
        st.write('Que percentagem de países de cada região corresponde a cada perfil?')
        st.caption('As percentagens abaixo usam todos os perfis classificáveis nas regiões selecionadas. O filtro de perfil afeta apenas o scatterplot, o mapa e as métricas, para que estas barras continuem a totalizar 100%.')

        # O denominador inclui TODOS os perfis por região, mesmo quando um perfil está oculto.
        df_barras_q3 = df_clusters_q3[df_clusters_q3['regiao_q3'].isin(regioes_ativas)].copy()

        if df_barras_q3.empty:
            st.info('Não existem regiões com países classificáveis para a composição.')
        else:
            distrib_q3 = pd.crosstab(
                df_barras_q3['regiao_q3'], df_barras_q3['perfil_saude'],
                normalize='index',
            ).mul(100).reindex(columns=PERFIS_Q3, fill_value=0)
            ordem_reg_q3 = distrib_q3['Mortalidade elevada'].sort_values(ascending=False).index.tolist()
            longa_q3 = (
                distrib_q3.reset_index().melt(
                    id_vars='regiao_q3', value_vars=PERFIS_Q3,
                    var_name='perfil_saude', value_name='percentagem',
                )
            )
            longa_q3['n_paises_regiao'] = longa_q3['regiao_q3'].map(
                df_barras_q3.groupby('regiao_q3').size()
            )
            fig_barras_q3 = px.bar(
                longa_q3, x='percentagem', y='regiao_q3', color='perfil_saude',
                orientation='h', barmode='stack',
                color_discrete_map=CORES_Q3,
                category_orders={
                    'perfil_saude': PERFIS_Q3,
                    'regiao_q3': ordem_reg_q3[::-1],
                },
                custom_data=['n_paises_regiao'],
                labels={
                    'percentagem': 'Países (%)',
                    'regiao_q3': 'Região', 'perfil_saude': 'Perfil de saúde',
                },
            )
            fig_barras_q3.update_traces(
                hovertemplate='%{y}<br>%{fullData.name}: %{x:.1f}%<br>'
                'Países na região: %{customdata[0]}<extra></extra>'
            )
            fig_barras_q3.update_layout(
                height=445, xaxis=dict(range=[0, 100]),
                yaxis_title='', margin=dict(l=10, r=20, t=20, b=45),
                legend=dict(itemclick=False, itemdoubleclick=False, title='Perfil de saúde'),
            )
            st.plotly_chart(fig_barras_q3, width='stretch')
            st.caption('Cada barra soma 100% dos países com três indicadores disponíveis. A América do Norte tem poucos países, pelo que a percentagem é menos estável.')

   
