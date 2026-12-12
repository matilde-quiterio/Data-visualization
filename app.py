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
# Quatro visualizações: scatterplot da mortalidade geral, mapa e boxplot
# da mortalidade infantil/materna e mapa dos perfis de saúde.
# O modelo de clusters é sempre treinado em 2023, sem depender dos filtros.

st.markdown('---')
st.markdown('### Mortalidade e Padrões Geográficos')

INDICADORES_Q3 = ['life_expectancy', 'under5_mortality', 'maternal_mortality']
PERFIS_Q3 = ['Mortalidade reduzida', 'Intermédio', 'Mortalidade elevada']
CORES_Q3 = {
    'Mortalidade reduzida': '#5b8fd1',
    'Intermédio': '#66c2a5',
    'Mortalidade elevada': '#a6d854',
}
UNIDADES_Q3 = {
    'under5_mortality': 'Óbitos por 1 000 nados-vivos',
    'maternal_mortality': 'Óbitos por 100 000 nados-vivos',
}

dados_q3 = dados.copy()
dados_q3['country_code'] = dados_q3['country_code'].astype('string').str.strip()
# A tradução das regiões já foi feita nos filtros globais.


@st.cache_resource(show_spinner=False)
def treinar_clusters_q3(referencia):
    """Treina em 2023 e devolve o mesmo modelo para todos os anos."""
    referencia = referencia.dropna(subset=INDICADORES_Q3).copy()
    scaler = StandardScaler()
    X = scaler.fit_transform(referencia[INDICADORES_Q3])
    modelo = KMeans(n_clusters=3, random_state=42, n_init=10)
    referencia['cluster'] = modelo.fit_predict(X)
    ordem = (referencia.groupby('cluster')['under5_mortality']
             .median().sort_values().index.tolist())
    nomes = dict(zip(ordem, PERFIS_Q3))
    return scaler, modelo, nomes, len(referencia)


ref_2023_q3 = dados_q3[dados_q3['year'] == 2023]
scaler_q3, modelo_q3, nomes_q3, n_ref_q3 = treinar_clusters_q3(ref_2023_q3)
ano_q3 = ano_selecionado  # Filtro global da barra lateral
base_q3 = dados_q3[
    (dados_q3['year'] == ano_q3) & dados_q3['regiao'].isin(regioes_ativas)
].copy()


def marcar_pais_q3(fig, df, eixo_x, eixo_y):
    """Destaca o país da sidebar sem retirar os outros da comparação."""
    if pais_escolhido == 'Todos':
        return
    selecionado = df[df['country_name'] == pais_escolhido].dropna(subset=[eixo_x, eixo_y])
    if not selecionado.empty:
        fig.add_trace(go.Scatter(
            x=selecionado[eixo_x], y=selecionado[eixo_y],
            mode='markers', name='País selecionado',
            marker=dict(symbol='circle-open', color='#facc15', size=17,
                        line=dict(width=3)),
            hovertext=selecionado['country_name'], hoverinfo='text',
        ))


def configurar_mapa_q3(fig, legenda=False):
    fig.update_layout(
        geo=dict(showframe=False, showcountries=True, showcoastlines=True,
                 showland=True, landcolor='#414752',
                 bgcolor='rgba(0,0,0,0)', projection_type='natural earth'),
        paper_bgcolor='rgba(0,0,0,0)',
        height=450, margin=dict(l=0, r=0, t=25, b=55),
    )
    if legenda:
        fig.update_layout(legend=dict(title='Perfil de saúde',
                                      orientation='h', x=0.5,
                                      xanchor='center', y=-0.08))


st.caption(f'Ano selecionado: {ano_q3} · Regiões: {len(regioes_ativas)} selecionadas')
aba_geral, aba_infantil, aba_perfis = st.tabs([
    'Mortalidade Geral', 'Mortalidade Infantil e Materna', 'Perfis de Saúde',
])

# 1. Esperança de vida × mortalidade geral
with aba_geral:
    st.subheader('Esperança de vida e mortalidade geral')
    st.write('Uma esperança de vida elevada implica sempre menor taxa bruta de mortalidade?')
    df_geral = base_q3.dropna(subset=['life_expectancy', 'death_rate'])
    if df_geral.empty:
        st.info('Não há dados para os filtros atuais.')
    else:
        fig_geral = px.scatter(
            df_geral, x='life_expectancy', y='death_rate',
            color='regiao', hover_name='country_name',
            labels={'life_expectancy': 'Esperança de vida (anos)',
                    'death_rate': 'Óbitos por 1 000 habitantes',
                    'regiao': 'Região'},
            title=f'Esperança de vida e mortalidade geral — {ano_q3}',
        )
        marcar_pais_q3(fig_geral, df_geral, 'life_expectancy', 'death_rate')
        fig_geral.update_layout(height=480)
        st.plotly_chart(fig_geral, width='stretch')
        st.caption(f'{len(df_geral)} países/territórios. A taxa bruta não é ajustada à idade;'
                   ' a estrutura etária pode influenciar a comparação.')

# 2. Mortalidade infantil e materna por país e região
with aba_infantil:
    st.subheader('Distribuição geográfica da mortalidade')
    st.write('Onde se concentram os valores de mortalidade infantil e materna?')
    indicadores_mortalidade = {
        'Menores de 5 anos': 'under5_mortality',
        'Mortalidade materna': 'maternal_mortality',
    }
    opcao = st.radio('Indicador', list(indicadores_mortalidade),
                     horizontal=True, key='q3_indicador')
    indicador = indicadores_mortalidade[opcao]
    df_regioes = base_q3.dropna(subset=[indicador, 'country_code']).copy()
    if df_regioes.empty:
        st.info('Não há dados para este indicador e os filtros selecionados.')
    else:
        fig_mapa = px.choropleth(
            df_regioes, locations='country_code', locationmode='ISO-3',
            color=indicador, hover_name='country_name',
            hover_data={'regiao': True, 'country_code': False},
            color_continuous_scale='YlOrRd',
            labels={indicador: UNIDADES_Q3[indicador], 'regiao': 'Região'},
        )
        configurar_mapa_q3(fig_mapa)
        fig_mapa.update_layout(coloraxis_colorbar=dict(
            orientation='h', x=0.5, xanchor='center', y=-0.12,
            len=0.8, thickness=12,
            title_text=UNIDADES_Q3[indicador],
        ))
        ordem = (df_regioes.groupby('regiao')[indicador]
                 .median().sort_values(ascending=False).index.tolist())
        fig_box = px.box(
            df_regioes, x=indicador, y='regiao', points='outliers',
            hover_name='country_name',
            category_orders={'regiao': ordem[::-1]},
            color_discrete_sequence=['#5b8fd1'],
            labels={indicador: UNIDADES_Q3[indicador], 'regiao': 'Região'},
        )
        fig_box.update_layout(height=450, showlegend=False,
                              yaxis_title='', margin=dict(l=5, r=5, t=25, b=50))
        fig_box.update_yaxes(automargin=True)
        col_mapa, col_box = st.columns(2)
        with col_mapa:
            st.markdown(f'**Mapa mundial — {opcao} ({ano_q3})**')
            st.plotly_chart(fig_mapa, width='stretch')
        with col_box:
            st.markdown(f'**Comparação regional — {opcao} ({ano_q3})**')
            st.plotly_chart(fig_box, width='stretch')
        st.caption(f'{len(df_regioes)} países/territórios com dados. '
                   'Os boxplots mostram medianas, dispersão e possíveis extremos; '
                   'o cinzento no mapa indica ausência de dados ou países fora da seleção.')

# 3. Perfis geográficos identificados com o K-Means de 2023
with aba_perfis:
    st.subheader('Distribuição geográfica dos perfis de saúde')
    st.write('Como se distribuem os perfis de saúde e como mudam face à referência de 2023?')
    df_perfis = base_q3.dropna(subset=INDICADORES_Q3 + ['country_code']).copy()
    if df_perfis.empty:
        st.info(f'Não existem dados completos em {ano_q3} para os três indicadores. '
                'Experimenta selecionar 2023.')
    else:
        df_perfis['cluster'] = modelo_q3.predict(
            scaler_q3.transform(df_perfis[INDICADORES_Q3])
        )
        df_perfis['perfil_saude'] = df_perfis['cluster'].map(nomes_q3)
        contagens = df_perfis['perfil_saude'].value_counts()
        for coluna, perfil in zip(st.columns(3), PERFIS_Q3):
            coluna.metric(perfil, int(contagens.get(perfil, 0)))
        fig_perfis = px.choropleth(
            df_perfis, locations='country_code', locationmode='ISO-3',
            color='perfil_saude', color_discrete_map=CORES_Q3,
            category_orders={'perfil_saude': PERFIS_Q3},
            hover_name='country_name',
            hover_data={'life_expectancy': ':.1f',
                        'under5_mortality': ':.1f',
                        'maternal_mortality': ':.1f',
                        'regiao': True, 'country_code': False,
                        'perfil_saude': False},
            labels={'perfil_saude': 'Perfil de saúde', 'regiao': 'Região',
                    'life_expectancy': 'Esperança de vida (anos)',
                    'under5_mortality': 'Mortalidade menores de 5 anos (‰)',
                    'maternal_mortality': 'Mortalidade materna (por 100 000)'},
        )
        configurar_mapa_q3(fig_perfis, legenda=True)
        st.plotly_chart(fig_perfis, width='stretch')
        st.caption(f'{len(df_perfis)} países classificados no ano {ano_q3} '
                   f'({n_ref_q3} países no treino de 2023). '
                   'O mesmo StandardScaler e K-Means são utilizados em todos os anos; '
                   'os filtros não voltam a treinar o modelo.')
        if pais_escolhido != 'Todos':
            selecionado = df_perfis[df_perfis['country_name'] == pais_escolhido]
            if not selecionado.empty:
                st.info(f'{pais_escolhido}: **{selecionado.iloc[0]["perfil_saude"]}** em {ano_q3}.')
            else:
                st.caption('O país selecionado não está representado nos dados completos e regiões atuais.')
        if ano_q3 == 2024:
            st.caption('Os dados incompletos de 2024 limitam a comparação temporal.')
