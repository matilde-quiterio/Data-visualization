import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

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




#######################################################################################
#----------------------------------------Conteúdo--------------------------------------


#Cabeçalho Principal do Dashboard
st.title("Análise de Indicadores de saúde")
st.markdown("---")
st.markdown("### Dinâmica da Esperança de Vida e Disparidades Socioeconómicas")



                                # --- Gráficp 1: Seleção de tipo de análise ---
st.markdown("###### Selecione o Tipo de Análise:")


# Criar um seletor de modo em linha
modo_analise = st.radio(
    "Modo de Visualização:",
    options=["Análise por País (Micro)", "Análise por Grupo de Rendimento (Macro)", "Análise por Género (Feminino e Masculino)"],
    horizontal=True,
    label_visibility="collapsed"
)


# Filtrar o dataframe global com base no intervalo de anos selecionado na sidebar
dados_filtrados = dados[(dados['year'] >= intervalo_anos[0]) & (dados['year'] <= intervalo_anos[1])]

# OPÇÃO 1: SE O UTILIZADOR ESCOLHER "ANÁLISE POR PAÍS"
# ---------------------------------------------------------------------

if modo_analise == "Análise por País (Micro)":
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

        evolucao_regioes = (
                    df_op1.dropna(subset=["regiao_pt", "life_expectancy"])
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
        media_regiao_anual = (
            df_op1[df_op1["regiao_pt"] == regiao_pais]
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
    
    # Aplicar filtro de rendimento da sidebar se não for "Todos"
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

# Anos que aparecem nos sliders
lista_anos= sorted(dados["year"].unique())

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
    col_ano, col_log = st.columns(2) #ficam lado a lado na página
    ano_pib = col_ano.select_slider("Ano:", options=lista_anos, value=2023, key="ano_pib")
    escala_log = col_log.checkbox("Escala logarítmica no PIB", value=True, key="log_pib")
    # Países no ano escolhido e sem os missing values
    dados_ano = dados[dados["year"] == ano_pib].dropna(subset=["gdp_per_capita", "life_expectancy"]).copy()
    n_total = dados[dados["year"] == ano_pib]["country_name"].nunique()

    if dados_ano.empty:
        st.warning(f"Não há dados de PIB per capita em {ano_pib}. Escolhe outro ano :'()")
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
            title=f"PIB per capita e esperança de vida em {ano_pib} ({len(dados_ano)} de {n_total} países com dados)",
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
            title=f"Quantos anos de vida se ganham cada vez que o PIB duplica? ({ano_pib})",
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

    ano_recursos = st.select_slider("Ano:", options=lista_anos, value=2018, key="ano_recursos")

    # Nomes em português
    recursos = {
        "physicians_per_1000": "Médicos por 1 000 habitantes",
        "nurses_per_1000": "Enfermeiros por 1 000 habitantes",
        "hospital_beds_per_1000": "Camas de hospital por 1 000 habitantes",
        "immunization_measles": "Vacinação contra o sarampo (% de crianças)",
    }

    # Países no ano escolhido
    dados_recursos = dados[dados["year"] == ano_recursos].copy()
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
        st.warning(f"Não há dados de recursos de saúde em {ano_recursos}. Escolhe outro ano :'(")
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
            title=f"Recursos de saúde e esperança de vida em {ano_recursos}",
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
            title=f"Que recurso está mais associado à esperança de vida? ({ano_recursos})",
        )
        fig_corr.update_yaxes(range=[0, 1])
        st.plotly_chart(fig_corr, width="stretch")
        st.caption(" Quando a correlação está perto de 1, a esperança de vida sobe quando o recurso aumenta. Perto de 0, não há relação.")

# SUBPERGUNTA 3: PAÍSES QUE FOGEM À REGRA
with aba_regra:
    st.subheader("Que países vivem mais ou menos do que seria de esperar?")

    ano_regra = st.select_slider("Ano:", options=lista_anos, value=2023, key="ano_regra")

    # Países do ano escolhido, sem missing values
    dados_regra = dados[dados["year"] == ano_regra].dropna(subset=["gdp_per_capita", "life_expectancy"]).copy()
    n_total_regra = dados[dados["year"] == ano_regra]["country_name"].nunique()

    if dados_regra.empty:
        st.warning(f"Não há dados de PIB per capita em {ano_regra}. Escolhe outro ano :'(")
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
            title=f"Países que vivem mais ou menos do que o esperado ({ano_regra})",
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
            title=f"Onde ficam os países que fogem à regra ({ano_regra}, {len(dados_regra)} de {n_total_regra} países com dados)",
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

st.markdown("---")
st.markdown("### Mortalidade e Padrões Geográficos")

aba_mortalidade, aba_regioes, aba_clusters = st.tabs([
    "Mortalidade Geral",
    "Mortalidade Infantil e Materna",
    "Perfis de Saúde (Clustering)"
])

# SUBPERGUNTA 1: ESPERANÇA DE VIDA E MORTALIDADE GERAL

with aba_mortalidade:
    st.subheader("Esperança de Vida vs. Mortalidade Geral")

    st.write(
        "Países com maior esperança de vida apresentam sempre "
        "menor taxa bruta de mortalidade?"
    )

    # Selecionar os dados de 2023
    dados_mortalidade = dados[
        dados['year'] == 2023
    ].dropna(subset=['life_expectancy', 'death_rate']).copy()

    # Regiões disponíveis
    regioes = sorted(dados_mortalidade['region'].dropna().unique())

    with st.popover("Filtrar regiões"):
        st.write("Selecione as regiões:")

        regioes_escolhidas = []

        for regiao in regioes:
            if st.checkbox(
                regiao,
                value=True,
                key=f"q3_{regiao}"
            ):
                regioes_escolhidas.append(regiao)

    # Aplicar os filtros
    dados_mortalidade = dados_mortalidade[
        dados_mortalidade['region'].isin(regioes_escolhidas)
    ]

    # Scatterplot interativo
    fig_mortalidade = px.scatter(
        dados_mortalidade,
        x='life_expectancy',
        y='death_rate',
        color='regiao',
        hover_name='country_name',
        hover_data={
            'life_expectancy': ':.2f',
            'death_rate': ':.2f',
            'regiao': False
        },
        labels={
            'life_expectancy': 'Esperança média de vida (anos)',
            'death_rate': 'Taxa bruta de mortalidade (por 1 000 habitantes)',
            'regiao': 'Região'
        },
        title='Esperança de Vida vs. Mortalidade Geral — 2023'
    )

    fig_mortalidade.update_layout(
        legend_title_text='Região',
        height=550
    )

    st.plotly_chart(fig_mortalidade, use_container_width=True)

    st.caption(
        "Cada ponto representa um país. Passe o rato sobre um ponto "
        "para consultar os respetivos indicadores."
    )
# SUBPERGUNTA 2: MORTALIDADE INFANTIL E MATERNA

with aba_regioes:
    st.subheader("Distribuição Geográfica da Mortalidade")

    st.write(
        "Quais são as regiões com maior e menor mortalidade "
        "infantil e materna?"
    )

    # Indicador a representar
    indicadores_mortalidade = {
        "Mortalidade infantil (menores de 5 anos)": "under5_mortality",
        "Mortalidade materna": "maternal_mortality"
    }

    indicador_escolhido = st.radio(
        "Indicador:",
        options=list(indicadores_mortalidade.keys()),
        horizontal=True,
        key="q3_indicador_mortalidade"
    )

    coluna_indicador = indicadores_mortalidade[indicador_escolhido]

    # Dados de 2023
    dados_mapa = dados[
        dados["year"] == 2023
    ].dropna(subset=[coluna_indicador, "country_code"]).copy()

    # Unidades
    unidades = {
        "under5_mortality": "Óbitos por 1 000 nados-vivos",
        "maternal_mortality": "Óbitos por 100 000 nados-vivos"
    }

    # Nomes mais curtos para o boxplot
    nomes_curtos = {
        "Médio Oriente, Norte de África, Afeganistão e Paquistão":
            "Médio Oriente e Norte de África",
        "América Latina e Caraíbas": "América Latina",
        "Ásia Oriental e Pacífico": "Ásia Oriental e Pacífico",
        "Europa e Ásia Central": "Europa e Ásia Central",
        "América do Norte": "América do Norte",
        "Sul da Ásia": "Sul da Ásia",
        "África Subsaariana": "África Subsaariana"
    }

    dados_mapa["regiao_curta"] = (
        dados_mapa["regiao"].replace(nomes_curtos)
    )

    # Colocar os dois gráficos lado a lado
    col_mapa, col_boxplot = st.columns([1, 1], gap="medium")

    # MAPA MUNDIAL

    fig_mapa = px.choropleth(
        dados_mapa,
        locations="country_code",
        locationmode="ISO-3",
        color=coluna_indicador,
        hover_name="country_name",
        hover_data={
            coluna_indicador: ":.1f",
            "regiao": True,
            "country_code": False
        },
        color_continuous_scale="YlOrRd",
        labels={
            coluna_indicador: unidades[coluna_indicador],
            "regiao": "Região"
        },
        title=f"Distribuição Mundial — {indicador_escolhido}"
    )

    fig_mapa.update_layout(
        geo=dict(
            showframe=False,
            showcoastlines=True,
            showcountries=True,
            showland=True,
            landcolor="#d1d5db",
            projection_type="natural earth",
            fitbounds="locations"
        ),
        coloraxis_colorbar=dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=-0.12,
            len=0.75,
            thickness=12,
            title_text=unidades[coluna_indicador]
        ),
        height=470,
        margin=dict(l=0, r=0, t=55, b=55)
    )

    with col_mapa:
        st.plotly_chart(fig_mapa, width="stretch")

        st.caption(
            "As cores mais escuras representam maior mortalidade. "
            "O cinzento indica ausência de dados ou de representação geográfica."
        )

    # -------------------------------------------------
    # BOXPLOT POR REGIÃO
    # -------------------------------------------------

    ordem_regioes = (
        dados_mapa.groupby("regiao_curta")[coluna_indicador]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )

    fig_boxplot = px.box(
        dados_mapa,
        x=coluna_indicador,
        y="regiao_curta",
        color_discrete_sequence=["#5b8fd1"],
        category_orders={"regiao_curta": ordem_regioes},
        hover_name="country_name",
        points="outliers",
        labels={
            coluna_indicador: unidades[coluna_indicador],
            "regiao_curta": "Região"
        },
        title=f"Comparação Regional — {indicador_escolhido}"
    )

    fig_boxplot.update_layout(
        showlegend=False,
        height=470,
        yaxis_title="",
        xaxis_title=unidades[coluna_indicador],
        margin=dict(l=10, r=10, t=55, b=55)
    )

    # Mostrar maior mortalidade em cima
    fig_boxplot.update_yaxes(
        categoryorder="array",
        categoryarray=ordem_regioes[::-1],
        automargin=True
    )

    with col_boxplot:
        st.plotly_chart(fig_boxplot, width="stretch")

        st.caption(
            "A linha central representa a mediana, a caixa os 50% "
            "centrais dos valores e os pontos isolados possíveis extremos."
        )