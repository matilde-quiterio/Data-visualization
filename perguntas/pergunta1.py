import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go


def mostrar_pergunta_1(dados, intervalo_anos, pais_escolhido, rendimento_escolhido):
    """Secção original movida de interface.py, sem alterar a lógica das análises."""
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
