import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def mostrar_pergunta_3(dados, intervalo_anos, pais_escolhido, rendimento_escolhido):
    """Secção original movida de interface.py, sem alterar a lógica das análises."""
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

    # Um ano para toda a Pergunta 3; respeita o intervalo da barra lateral.
    # Excluímos anos sem cobertura para os três indicadores (2024 neste dataset).
    anos_q3_validos = [
        int(ano) for ano, grupo in dados_q3.groupby('year')
        if grupo[INDICADORES_Q3].notna().all(axis=1).any()
    ]
    anos_q3_no_intervalo = [
        ano for ano in anos_q3_validos if intervalo_anos[0] <= ano <= intervalo_anos[1]
    ]

    if not anos_q3_no_intervalo:
        st.warning(
            'O intervalo global selecionado não contém anos com os três indicadores '
            'necessários para a Pergunta 3. É apresentada a referência de 2023; '
            'altera o intervalo global para explorar outros anos.'
        )
        anos_q3_no_intervalo = [2023]

    ano_q3_preferido = 2023 if 2023 in anos_q3_no_intervalo else anos_q3_no_intervalo[-1]
    if st.session_state.get('q3_ano_selecionado') not in anos_q3_no_intervalo:
        st.session_state['q3_ano_selecionado'] = ano_q3_preferido

    col_ano_q3, col_regiao_q3 = st.columns([1, 1.15])
    with col_ano_q3:
        ano_q3 = st.select_slider(
            'Ano da Pergunta 3', options=anos_q3_no_intervalo,
            key='q3_ano_selecionado'
        )

    # Seleção comum às três abas. País é destaque, não exclusão do contexto.
    with col_regiao_q3:
        regioes_q3 = sorted(dados_q3['regiao_q3'].dropna().unique().tolist())
        with st.popover('Filtrar regiões (Pergunta 3)', use_container_width=True):
            st.caption('As regiões selecionadas afetam os gráficos das três abas.')
            regioes_ativas_q3 = [
                nome for nome in regioes_q3
                if st.checkbox(nome, value=True, key=f'q3_region_{nome}')
            ]

    base_ano_q3 = dados_q3.loc[dados_q3['year'] == ano_q3].copy()
    base_visivel_q3 = base_ano_q3[base_ano_q3['regiao_q3'].isin(regioes_ativas_q3)].copy()

    # Filtro global de rendimento: a coluna de rendimento não participa no K-Means.
    if rendimento_escolhido != 'Todos':
        base_visivel_q3 = base_visivel_q3[
            base_visivel_q3['income_level'].astype('string') == rendimento_escolhido
        ].copy()

    st.caption(
        f'Dados de {ano_q3} · Referência dos clusters: 2023 · '
        'O intervalo de anos e o grupo de rendimento da barra lateral são respeitados. '
        'Um país selecionado na barra lateral é destacado, sem ocultar os restantes.'
    )
    if not regioes_ativas_q3:
        st.info('Nenhuma região selecionada. Abre o filtro da Pergunta 3 para escolher pelo menos uma.')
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
            df_clusters_q3['regiao_q3'].isin(regioes_ativas_q3)
            & df_clusters_q3['perfil_saude'].isin(perfis_ativos_q3)
        ].copy()
        if rendimento_escolhido != 'Todos':
            df_clusters_vis_q3 = df_clusters_vis_q3[
                df_clusters_vis_q3['income_level'].astype('string') == rendimento_escolhido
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
        st.caption('As percentagens abaixo usam todos os perfis classificáveis nas regiões e rendimento selecionados. O filtro de perfil afeta apenas o scatterplot, o mapa e as métricas, para que estas barras continuem a totalizar 100%.')

        # O denominador inclui TODOS os perfis por região, mesmo quando um perfil está oculto.
        df_barras_q3 = df_clusters_q3[df_clusters_q3['regiao_q3'].isin(regioes_ativas_q3)].copy()
        if rendimento_escolhido != 'Todos':
            df_barras_q3 = df_barras_q3[
                df_barras_q3['income_level'].astype('string') == rendimento_escolhido
            ].copy()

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

        with st.expander('Metodologia, interpretação e limitações', expanded=False):
            st.markdown(
                '**Três indicadores:** esperança de vida (anos), mortalidade de menores de 5 anos '
                '(por 1 000 nados-vivos) e mortalidade materna (por 100 000 nados-vivos). '
                'O StandardScaler e o K-Means foram ajustados em **2023** com os países que '
                'tinham todos os indicadores disponíveis. No notebook comparamos k de 2 a 8: '
                'k=2 teve silhouette 0,598; escolhemos k=3 (0,518) para distinguir também '
                'um perfil intermédio. Para outros anos usamos a previsão do mesmo modelo, '
                'sem recalibrar o scaler ou o K-Means.'
            )
            st.markdown(
                '**Interpretação:** os grupos traduzem padrões conjuntos dos indicadores, '
                'não classificações oficiais dos sistemas de saúde. A distribuição não '
                'coincide totalmente com as regiões geográficas. Valores extremos, '
                'incompletude, composição dos países e a escolha do ano de referência '
                'podem influenciar os resultados. Não inferimos causalidade.'
            )
            st.markdown(
                '**Filtros:** ano selecionado na Pergunta 3 dentro do intervalo global; '
                'rendimento da barra lateral e regiões da Pergunta 3 aplicados às vistas; '
                'país da barra lateral destacado a amarelo. A composição regional mantém '
                'todos os perfis no denominador mesmo quando são ocultados no mapa.'
            )
