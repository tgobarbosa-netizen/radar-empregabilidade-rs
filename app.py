import streamlit as st
import pandas as pd
import plotly.express as px
from src.inference import (
    NIVEIS_HIERARQUICOS,
    SUBCATEGORIAS_POR_AREA,
    prever_perfil,
    buscar_demanda_reversa,
    buscar_serie_historica_rs,
    buscar_evolucao_salario_escolaridade,
    buscar_distribuicao_hierarquica_rs,
    obter_municipios_disponiveis,
    obter_periodos_disponiveis,
)

st.set_page_config(
    page_title="Radar de Empregabilidade RS | ODS 8",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Radar de Empregabilidade & Demanda Ocupacional (RS)")
st.markdown(
    "Sistema de apoio à decisão profissional baseado em microdados reais do **Novo CAGED (RS)** "
    "alinhado à **ODS 8 (Meta 8.6 — Trabalho Decente e Inserção Jovem)**."
)

tab1, tab2, tab3 = st.tabs([
    "🎓 Modo Estudante (Inferência de Perfil)",
    "🧭 Radar Reverso (Demanda por Região)",
    "📋 Sobre o Projeto & ODS 8",
])

# ==========================================
# ABA 1: INFERÊNCIA DE PERFIL DO ESTUDANTE
# ==========================================
with tab1:
    st.subheader("Simule suas probabilidades de absorção no mercado gaúcho")
    col_form, col_res = st.columns([1, 2], gap="large")

    lista_municipios = obter_municipios_disponiveis()

    with col_form:
        with st.container(border=True):
            municipio = st.selectbox("Município (RS)", lista_municipios)
            idade = st.slider("Idade", min_value=16, max_value=65, value=23)
            sexo = st.selectbox("Sexo", ["Feminino", "Masculino"])
            escolaridade = st.selectbox(
                "Grau de Instrução",
                [
                    "Fundamental Completo",
                    "Médio Incompleto",
                    "Médio Completo",
                    "Superior Incompleto",
                    "Superior Completo",
                    "Pós-Graduação",
                ],
                index=3,
            )
            area_interesse = st.selectbox(
                "Grande Área de Interesse (CBO)",
                list(SUBCATEGORIAS_POR_AREA.keys()),
            )
            subcategoria = st.selectbox(
                "Subcategoria (Nível 2 — Especialidade CBO)",
                SUBCATEGORIAS_POR_AREA[area_interesse],
                help="Desce 1 nível dentro da Grande Área selecionada para refinar as famílias ocupacionais.",
            )
            nivel_hierarquico = st.selectbox(
                "Nível Hierárquico Alvo (CBO 2002)",
                NIVEIS_HIERARQUICOS,
                index=0,
                help="Filtra a inferência pela estrutura hierárquica granulada da CBO respeitando a subcategoria.",
            )
            modo_neutro = st.checkbox(
                "Ativar Modo Neutro (mitigar viés histórico de gênero na predição)",
                value=False,
            )
            submitted = st.button("Analisar Oportunidades", type="primary", use_container_width=True)

    with col_res:
        if submitted:
            payload = {
                "municipio": municipio,
                "idade": idade,
                "sexo": sexo,
                "escolaridade": escolaridade,
                "area_interesse": area_interesse,
                "subcategoria": subcategoria,
                "nivel_hierarquico": nivel_hierarquico,
                "modo_neutro": modo_neutro,
            }
            resultado = prever_perfil(payload)
            df_top = pd.DataFrame(resultado["top_ocupacoes"])

            if resultado.get("aviso_filtro"):
                st.warning(resultado["aviso_filtro"])

            tag_modo = " | 🛡️ Modo Neutro Ativo" if modo_neutro else ""
            st.success(f"Inferência concluída com base nos dados reais de **{municipio}** ({escolaridade}){tag_modo}.")

            # Destaque da Ocupação Principal (Nome completo + Código CBO + Subcategoria + Nível Hierárquico)
            top1 = df_top.iloc[0]
            tendencia = top1["tendencia_salario_pct"]
            sinal = "+" if tendencia > 0 else ""

            st.markdown(
                f"""
                <div style="background-color: #1E2530; padding: 14px 18px; border-radius: 8px; border-left: 4px solid #00C896; margin-bottom: 14px;">
                    <span style="font-size: 13px; color: #9BA3AF; text-transform: uppercase; letter-spacing: 0.5px;">
                        Ocupação Mais Provável — CBO {top1['cbo_codigo']} • {top1['subcategoria']} • {top1['nivel_hierarquico']}
                    </span><br>
                    <span style="font-size: 20px; font-weight: 700; color: #FFFFFF;">{top1['ocupacao_limpa']}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Métricas de destaque
            m1, m2, m3 = st.columns(3)
            m1.metric(
                label="Afinidade com o Perfil",
                value=f"{top1['probabilidade']*100:.1f}%",
                delta=f"{top1['nivel_hierarquico']}",
                delta_color="off",
                help=f"Família Ocupacional CBO {top1['cbo_codigo']}: {top1['ocupacao_limpa']}",
            )
            m2.metric(
                label="Salário Estimado de Entrada",
                value=f"R$ {top1['salario_estimado']:,.2f}",
                delta=f"{sinal}{tendencia:.1f}% (var. trimestral)",
                help="Variação percentual do salário médio de admissão no último trimestre registrado no Novo CAGED.",
            )
            m3.metric(
                label="Admissões na Base RS (12m)",
                value=f"{top1['saldo_vagas_12m']:,} contratações",
                delta="Volume observado",
            )

            # Gráfico de barras das Top 5 ocupações colorido por Nível Hierárquico
            fig = px.bar(
                df_top,
                x="probabilidade",
                y="ocupacao",
                color="nivel_hierarquico",
                orientation="h",
                text=df_top["probabilidade"].apply(lambda x: f"{x*100:.1f}%"),
                title="Top 5 Ocupações (CBO) Inferidas pelo Modelo por Nível Hierárquico",
                labels={
                    "probabilidade": "Probabilidade Estimada",
                    "ocupacao": "Ocupação (CBO)",
                    "nivel_hierarquico": "Nível Hierárquico",
                },
            )
            fig.update_layout(yaxis=dict(autorange="reversed"), height=340)
            st.plotly_chart(fig, use_container_width=True)

            # Bloco de Tradução Prática
            maior_volume = df_top.sort_values(by="saldo_vagas_12m", ascending=False).iloc[0]
            with st.expander("💡 O que esses números significam na prática para você?", expanded=True):
                st.markdown(
                    f"- **Alvo Principal:** Seu perfil tem maior afinidade estatística com **{top1['ocupacao_limpa']}** (CBO {top1['cbo_codigo']} — **{top1['subcategoria']}** | nível **{top1['nivel_hierarquico']}**).\n"
                    f"- **Porta de Entrada Rápida:** Entre as ocupações correlatas ao seu perfil, a que apresenta maior giro de contratações no RS é **{maior_volume['ocupacao_limpa']}** ({maior_volume['saldo_vagas_12m']:,} admissões registradas).\n"
                    f"- **Termômetro de Remuneração:** A estimativa de **R$ {top1['salario_estimado']:,.2f}** reflete o padrão real de contratação declarado pelas empresas no Novo CAGED para o seu grau de instrução e município."
                )

            if resultado.get("gemini_ativo"):
                st.caption("✨ Trilha de capacitação gerada em tempo real via **Google Gemini**")
            else:
                st.caption("ℹ️ Modo Contingência Local (Verifique o diagnóstico abaixo)")

            st.info(resultado["trilha_recomendada"])
        else:
            st.info("👈 Preencha seu perfil ao lado e clique em **Analisar Oportunidades** para rodar a inferência real.")

# ==========================================
# ABA 2: ENGENHARIA REVERSA DE DEMANDA
# ==========================================
with tab2:
    st.subheader("Radar Reverso: Onde há maior escassez e absorção de profissionais?")
    st.caption(
        "Explore os dados reais do Novo CAGED (RS) tanto no acumulado de 12 meses quanto "
        "por trimestre ou mês para identificar polos de aceleração e sazonalidade."
    )

    periodos_disp = obter_periodos_disponiveis()

    f1, f2, f3 = st.columns([2, 2, 2])
    with f1:
        area_radar = st.selectbox(
            "Área Profissional (CBO):",
            list(SUBCATEGORIAS_POR_AREA.keys()),
        )
    with f2:
        granularidade = st.radio(
            "Escala Temporal:",
            ["Acumulado 12 Meses", "Por Trimestre", "Mensal"],
            horizontal=True,
        )
    with f3:
        if granularidade == "Acumulado 12 Meses":
            periodo_selecionado = st.selectbox("Período de Referência:", ["Últimos 12 Meses"])
        elif granularidade == "Por Trimestre":
            periodo_selecionado = st.select_slider(
                "Deslize o Trimestre:",
                options=periodos_disp["trimestres"],
                value=periodos_disp["trimestres"][-1],
            )
        else:
            periodo_selecionado = st.select_slider(
                "Deslize o Mês (AAAAMM):",
                options=periodos_disp["meses"],
                value=periodos_disp["meses"][-1],
            )

    df_radar = pd.DataFrame(buscar_demanda_reversa(area_radar, granularidade, periodo_selecionado))

    # Mapa Geográfico Interativo do RS (Plotly MapLibre)
    fig_mapa = px.scatter_map(
        df_radar,
        lat="lat",
        lon="lon",
        size="saldo_liquido",
        color="indice_aquecimento",
        hover_name="municipio",
        hover_data={
            "lat": False,
            "lon": False,
            "saldo_liquido": True,
            "salario_medio_admissao": ":.2f",
            "indice_aquecimento": True,
        },
        color_continuous_scale="Viridis",
        size_max=34,
        zoom=5.6,
        center={"lat": -30.2, "lon": -53.0},
        map_style="carto-darkmatter",
        title=f"Mapa de Calor Ocupacional (RS) — {area_radar} ({periodo_selecionado})",
        labels={
            "saldo_liquido": "Saldo Líquido de Vagas",
            "salario_medio_admissao": "Salário Médio (R$)",
            "indice_aquecimento": "Índice de Aquecimento",
        },
    )
    fig_mapa.update_layout(height=420, margin={"r": 0, "t": 40, "l": 0, "b": 0})
    st.plotly_chart(fig_mapa, use_container_width=True)

    c1, c2 = st.columns([3, 2])
    df_top_mun = df_radar.head(15)
    with c1:
        fig_radar = px.bar(
            df_top_mun,
            x="municipio",
            y="indice_aquecimento",
            color="saldo_liquido",
            text="indice_aquecimento",
            title=f"Top 15 Municípios Mais Aquecidos ({periodo_selecionado})",
            labels={
                "municipio": "Município (RS)",
                "indice_aquecimento": "Índice de Aquecimento (0-100)",
                "saldo_liquido": "Saldo de Vagas",
            },
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    with c2:
        st.markdown(f"**Ranking Completo por Município ({periodo_selecionado})**")
        cols_exibir = ["municipio", "saldo_liquido", "salario_medio_admissao", "indice_aquecimento"]
        st.dataframe(
            df_radar[cols_exibir].style.format({"salario_medio_admissao": "R$ {:,.2f}"}),
            use_container_width=True,
            hide_index=True,
        )

    # Série Histórica Trimestral Consolidada
    st.divider()
    df_hist = pd.DataFrame(buscar_serie_historica_rs(area_radar))
    h1, h2 = st.columns(2)
    with h1:
        fig_hist_vagas = px.area(
            df_hist,
            x="periodo",
            y="saldo_vagas",
            markers=True,
            title=f"Evolução Trimestral do Saldo de Vagas (RS) — {area_radar}",
            labels={"periodo": "Trimestre", "saldo_vagas": "Saldo Líquido de Admissões"},
        )
        fig_hist_vagas.update_layout(height=300)
        st.plotly_chart(fig_hist_vagas, use_container_width=True)

    with h2:
        fig_hist_sal = px.line(
            df_hist,
            x="periodo",
            y="salario_medio_admissao",
            markers=True,
            title=f"Evolução do Salário Médio de Admissão (R$) — {area_radar}",
            labels={"periodo": "Trimestre", "salario_medio_admissao": "Salário Médio (R$)"},
        )
        fig_hist_sal.update_layout(height=300)
        st.plotly_chart(fig_hist_sal, use_container_width=True)

    # Bloco: Evolução Salarial por Escolaridade + Distribuição Hierárquica Granulada
    st.divider()
    e1, e2 = st.columns([3, 2])
    with e1:
        df_esc = pd.DataFrame(buscar_evolucao_salario_escolaridade(area_radar))
        fig_esc = px.line(
            df_esc,
            x="periodo",
            y="salario_medio",
            color="escolaridade",
            markers=True,
            title=f"Evolução do Salário de Entrada por Escolaridade (RS) — {area_radar}",
            labels={
                "periodo": "Trimestre",
                "salario_medio": "Salário Médio de Entrada (R$)",
                "escolaridade": "Grau de Instrução",
            },
        )
        fig_esc.update_layout(height=340)
        st.plotly_chart(fig_esc, use_container_width=True)

    with e2:
        df_hier = pd.DataFrame(buscar_distribuicao_hierarquica_rs(area_radar))
        fig_hier = px.bar(
            df_hier,
            x="total_admissoes",
            y="nivel_hierarquico",
            orientation="h",
            text=df_hier["salario_medio"].apply(lambda x: f"R$ {x:,.0f}"),
            title=f"Admissões & Salário Ponderado por Nível — {area_radar}",
            labels={
                "total_admissoes": "Admissões Observadas (RS)",
                "nivel_hierarquico": "Nível CBO 2002 (Granulado)",
            },
        )
        fig_hier.update_layout(yaxis=dict(autorange="reversed"), height=340)
        st.plotly_chart(fig_hier, use_container_width=True)
        st.caption(
            "Nota metodológica: A classificação separa 'Especialista Sênior (TI & Engenharia)' (onde admissões "
            "CLT de alta complexidade superam R$ 10 mil) de 'Gerência Comercial & Operações' (onde predominam "
            "contratações externas de gerentes de varejo/serviços no Novo CAGED)."
        )

# ==========================================
# ABA 3: DOCUMENTAÇÃO E ODS 8
# ==========================================
with tab3:
    st.markdown("""
    ### Justificativa e Alinhamento com a ODS 8
    * **Objetivo:** ODS 8 — Trabalho Decente e Crescimento Econômico (Meta 8.6).
    * **Fonte de Dados:** Microdados oficiais do Novo CAGED (Ministério do Trabalho e Emprego) — últimos 12 meses do Rio Grande do Sul, enriquecidos com coordenadas municipais do IBGE e nomenclatura oficial da CBO 2002.
    * **Arquitetura Híbrida de IA:** 
      * **Machine Learning Supervisionado:** Modelos `RandomForestClassifier` (classificação multiclasse das Top 5 famílias CBO com filtro em cascata de Subcategoria e Nível Hierárquico) e `RandomForestRegressor` (estimativa salarial de entrada) validados temporalmente.
      * **IA Generativa:** Integração via REST API com `Google Gemini` (descoberta dinâmica de modelos ativos) para planos de capacitação personalizados.
      * **Ética e Mitigação de Viés:** Funcionalidade de **Modo Neutro**, que realiza inferência contrafactual igualando os pesos de gênero para evitar a reprodução de disparidades históricas do mercado.
    """)
