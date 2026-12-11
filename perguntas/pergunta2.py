import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go


def mostrar_pergunta_2(dados, pais_escolhido):
    """Secção original movida de interface.py, sem alterar a lógica das análises."""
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
