import pandas as pd
import plotly.express as px
import streamlit as st

from src.inference import (
    calcular_kpis_area,
    carregar_metadados_modelos,
    escapar,
    obter_municipios_disponiveis,
    obter_niveis,
    obter_periodos_disponiveis,
    obter_subcategorias,
    prever_perfil,
    buscar_demanda_reversa,
    buscar_distribuicao_hierarquica_rs,
    buscar_salario_escolaridade,
    buscar_serie_historica_rs,
    SUBCATEGORIAS_POR_AREA,
)

st.set_page_config(page_title="Radar de Empregabilidade RS | ODS 8", page_icon="📊", layout="wide")

# ------------------------------------------------------------------------------
# Estilo dos cards (funciona nos temas claro e escuro: cores herdadas + bordas translúcidas)
# ------------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .kpi-card {border: 1px solid rgba(128,128,128,.28); border-radius: 12px; padding: 14px 16px;
               min-height: 128px; background: rgba(0,200,150,.04);}
    .kpi-label {font-size: 12px; text-transform: uppercase; letter-spacing: .5px; opacity: .7; margin-bottom: 4px;}
    .kpi-value {font-size: 26px; font-weight: 700; line-height: 1.15;}
    .kpi-value.small {font-size: 17px;}
    .kpi-sub {font-size: 13px; opacity: .75; margin-top: 4px;}
    .up {color: #00A87E;} .down {color: #E5484D;}
    .hero {border-left: 5px solid #00C896; border-radius: 10px; padding: 14px 18px; margin: 4px 0 14px 0;
           background: rgba(0,200,150,.08);}
    .hero .tag {font-size: 12px; text-transform: uppercase; letter-spacing: .5px; opacity: .75;}
    .hero .title {font-size: 22px; font-weight: 700;}
    .plan-card {border: 1px solid rgba(128,128,128,.28); border-radius: 12px; padding: 14px 16px; min-height: 150px;}
    .plan-card h4 {margin: 0 0 8px 0; font-size: 15px;}
    .chip {display: inline-block; padding: 4px 10px; margin: 3px 4px 3px 0; border-radius: 999px;
           font-size: 13px; background: rgba(0,200,150,.14); border: 1px solid rgba(0,200,150,.35);}
    .chip.alt {background: rgba(99,102,241,.12); border-color: rgba(99,102,241,.35);}
    .plan-card ul {margin: 0; padding-left: 18px;} .plan-card li {margin-bottom: 4px; font-size: 14px;}
    .next-step {border-radius: 12px; padding: 14px 16px; min-height: 150px; background: rgba(245,158,11,.10);
                border: 1px solid rgba(245,158,11,.40);}
    .next-step h4 {margin: 0 0 6px 0; font-size: 15px;}
    </style>
    """,
    unsafe_allow_html=True,
)


def kpi_card(label: str, valor: str, sub: str = "", pequeno: bool = False) -> str:
    classe = "kpi-value small" if pequeno else "kpi-value"
    return (f'<div class="kpi-card"><div class="kpi-label">{escapar(label)}</div>'
            f'<div class="{classe}">{escapar(valor)}</div><div class="kpi-sub">{sub}</div></div>')


def seta(valor):
    if valor is None:
        return '<span>sem comparação</span>'
    classe, simbolo = ("up", "▲") if valor >= 0 else ("down", "▼")
    return f'<span class="{classe}">{simbolo} {("+" if valor >= 0 else "") + pct(valor)}</span>'


def brl(valor) -> str:
    return f"R$ {valor:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def pct(valor, casas: int = 1) -> str:
    return f"{valor:.{casas}f}%".replace(".", ",")


def encurtar(texto: str, n: int = 62) -> str:
    return texto if len(texto) <= n else texto[: n - 1].rstrip() + "…"


st.title("📊 Radar de Empregabilidade & Demanda Ocupacional (RS)")
st.markdown(
    "Apoio à decisão profissional com microdados do **Novo CAGED (RS, 05/2025 a 04/2026)**, "
    "alinhado à **ODS 8 — meta 8.6 (inserção de jovens no trabalho)**."
)

tab1, tab2, tab3 = st.tabs([
    "🎓 Modo Estudante",
    "🧭 Radar Reverso",
    "📋 Sobre o Projeto & ODS 8",
])

# ==========================================
# ABA 1: MODO ESTUDANTE
# ==========================================
with tab1:
    kpi_box = st.container()
    st.write("")
    col_form, col_res = st.columns([1, 2], gap="large")

    with col_form:
        with st.container(border=True):
            st.markdown("**Seu perfil**")
            municipio = st.selectbox("Município (RS)", obter_municipios_disponiveis())
            idade = st.slider("Idade", min_value=16, max_value=65, value=21)
            sexo = st.selectbox("Sexo", ["Feminino", "Masculino"])
            escolaridade = st.selectbox(
                "Grau de instrução",
                ["Fundamental Completo", "Médio Incompleto", "Médio Completo",
                 "Superior Incompleto", "Superior Completo", "Pós-Graduação"],
                index=3,
            )
            area_interesse = st.selectbox("Grande área de interesse", list(SUBCATEGORIAS_POR_AREA.keys()), index=1)
            subcategoria = st.selectbox(
                "Subcategoria",
                obter_subcategorias(area_interesse),
                help="Só aparecem subcategorias com ocupações cobertas pelo modelo.",
            )
            nivel_hierarquico = st.selectbox(
                "Nível hierárquico (CBO 2002)",
                obter_niveis(area_interesse, subcategoria),
                help="Só aparecem níveis existentes na área e subcategoria escolhidas.",
            )
            modo_neutro = st.checkbox(
                "Modo Neutro (o sexo informado não altera o resultado)",
                value=False,
                help="Calcula a previsão para os dois sexos e usa a média.",
            )
            submitted = st.button("Analisar oportunidades", type="primary", width="stretch")

    # ---------- KPIs da área (atualizam ao trocar a área) ----------
    with kpi_box:
        k = calcular_kpis_area(area_interesse)
        st.markdown(f"##### Panorama de **{area_interesse}** no RS")
        if k:
            c1, c2, c3, c4 = st.columns(4)
            tri = k["trimestres_comparados"]
            ref_tri = f"{tri[-1]} vs {tri[0]}" if len(tri) == 2 else ""
            c1.markdown(kpi_card("Salário médio de entrada", brl(k["salario_medio"]),
                                 f"{seta(k['variacao_salarial_pct'])} <span>{escapar(ref_tri)}</span>"),
                        unsafe_allow_html=True)
            n_oc = k["n_ocupacoes"]
            c2.markdown(kpi_card("Fatia das contratações", pct(k["participacao_pct"]),
                                 "das admissões nas 40 ocupações mais comuns do RS"),
                        unsafe_allow_html=True)
            if n_oc > 1:
                c3.markdown(kpi_card("Quem mais contrata", encurtar(k["mais_contrata_nome"]),
                                     f"{pct(k['mais_contrata_pct'], 0)} das admissões da área", pequeno=True),
                            unsafe_allow_html=True)
                c4.markdown(kpi_card("Mais bem paga na área", encurtar(k["mais_paga_nome"]),
                                     f"salário médio de entrada {brl(k['mais_paga_salario'])}", pequeno=True),
                            unsafe_allow_html=True)
            else:
                c3.markdown(kpi_card("Ocupação coberta", encurtar(k["mais_contrata_nome"]),
                                     "única família CBO da área entre as 40 mais comuns", pequeno=True),
                            unsafe_allow_html=True)
                c4.markdown(kpi_card("Ocupações da área no modelo", str(n_oc),
                                     "a cobertura será ampliada nas próximas versões"),
                            unsafe_allow_html=True)
            st.caption("Fonte: admissões do Novo CAGED nas 40 ocupações mais frequentes do RS (05/2025–04/2026). "
                       "Variação entre os dois últimos trimestres completos.")
        else:
            st.info("Sem dados para esta área.")

    # ---------- Resultado ----------
    with col_res:
        if not submitted:
            st.info("👈 Preencha seu perfil e clique em **Analisar oportunidades**.")
        else:
            with st.spinner("Calculando ocupações e montando seu plano..."):
                resultado = prever_perfil({
                    "municipio": municipio, "idade": idade, "sexo": sexo, "escolaridade": escolaridade,
                    "area_interesse": area_interesse, "subcategoria": subcategoria,
                    "nivel_hierarquico": nivel_hierarquico, "modo_neutro": modo_neutro,
                })

            if resultado.get("origem_modelo") == "contingencia":
                st.warning("Os modelos salvos não puderam ser carregados. Resultados gerados por modelos de "
                           "contingência treinados com dados simulados — use só para demonstração.")
            if resultado.get("aviso_filtro"):
                st.warning(resultado["aviso_filtro"])

            ocupacoes = resultado.get("top_ocupacoes", [])
            if not ocupacoes:
                st.error("Não foi possível gerar recomendações.")
            else:

                df_top = pd.DataFrame(ocupacoes)
                top1 = df_top.iloc[0]
                tag_neutro = " · 🛡️ Modo Neutro" if modo_neutro else ""

                st.markdown(
                    f'<div class="hero"><div class="tag">Ocupação com maior afinidade · CBO {escapar(top1["cbo_codigo"])} · '
                    f'{escapar(top1["subcategoria"])} · {escapar(top1["nivel_hierarquico"])}{escapar(tag_neutro)}</div>'
                    f'<div class="title">{escapar(top1["ocupacao_limpa"])}</div></div>',
                    unsafe_allow_html=True,
                )

                m1, m2, m3 = st.columns(3)
                unica = len(df_top) == 1
                if unica:
                    m1.markdown(kpi_card("Afinidade relativa", "—", "única ocupação desta seleção no modelo"),
                                unsafe_allow_html=True)
                else:
                    m1.markdown(kpi_card("Afinidade relativa", pct(top1["probabilidade"] * 100, 0),
                                         "entre as ocupações da área no modelo"), unsafe_allow_html=True)
                obs = top1["salario_observado"]
                sub_sal = f"média observada {brl(obs)}" if pd.notna(obs) else "estimativa do modelo"
                m2.markdown(kpi_card("Salário estimado para você", brl(top1["salario_estimado"]), sub_sal),
                            unsafe_allow_html=True)
                part = top1["participacao_area_pct"]
                m3.markdown(kpi_card("Peso nas contratações da área",
                                     pct(part, 0) if pd.notna(part) else "—",
                                     f"tendência salarial {seta(top1['tendencia_salario_pct'])}"),
                            unsafe_allow_html=True)

                st.write("")
                if unica:
                    st.info("Esta seleção tem só uma família CBO entre as 40 mais frequentes no RS. "
                            "Experimente outra subcategoria ou área para comparar ocupações.")
                fig = px.bar(
                    df_top, x="probabilidade", y="ocupacao_limpa", color="nivel_hierarquico", orientation="h",
                    text=df_top["probabilidade"].apply(lambda x: f"{x * 100:.0f}%"),
                    title="Ocupações com maior afinidade com o seu perfil",
                    labels={"probabilidade": "Afinidade relativa", "ocupacao_limpa": "",
                            "nivel_hierarquico": "Nível"},
                    hover_data={"salario_estimado": ":.2f", "cbo_codigo": True},
                    category_orders={"ocupacao_limpa": df_top["ocupacao_limpa"].tolist()},
                )
                fig.update_layout(yaxis=dict(autorange="reversed"), height=330, xaxis_tickformat=".0%",
                                  legend=dict(orientation="h", y=-0.25))
                if not unica:
                    st.plotly_chart(fig, width="stretch")

                # ---------- Plano de capacitação em cards ----------
                trilha = resultado["trilha"]
                st.markdown("#### 🚀 Seu plano de capacitação")
                if trilha.get("resumo"):
                    st.markdown(f"_{escapar(trilha['resumo'])}_")

                chips_comp = "".join(f'<span class="chip">{escapar(c)}</span>' for c in trilha["competencias"])
                chips_ferr = "".join(f'<span class="chip alt">{escapar(f)}</span>' for f in trilha["ferramentas"])
                lista_cursos = "".join(f"<li>{escapar(c)}</li>" for c in trilha["cursos"]) or "<li>—</li>"

                p1, p2 = st.columns(2)
                p1.markdown(f'<div class="plan-card"><h4>🧠 Competências-chave</h4>{chips_comp}</div>',
                            unsafe_allow_html=True)
                p2.markdown(f'<div class="plan-card"><h4>🛠️ Ferramentas mais pedidas</h4>{chips_ferr}</div>',
                            unsafe_allow_html=True)
                st.write("")
                p3, p4 = st.columns(2)
                p3.markdown(f'<div class="plan-card"><h4>🎓 Onde aprender</h4><ul>{lista_cursos}</ul></div>',
                            unsafe_allow_html=True)
                p4.markdown(f'<div class="next-step"><h4>✅ Próximo passo (esta semana)</h4>'
                            f'{escapar(trilha["proximo_passo"])}</div>', unsafe_allow_html=True)

                st.caption("✨ Plano gerado pelo Google Gemini — confira as informações antes de se matricular."
                           if resultado.get("gemini_ativo") else
                           "ℹ️ Plano padrão por área (IA generativa indisponível no momento).")

                with st.expander("💡 Como ler estes números"):
                    st.markdown(
                        "- **Afinidade relativa** é a saída do classificador entre as ocupações da área escolhida. "
                        "Não é a chance real de conseguir a vaga.\n"
                        "- **Salário estimado** vem do regressor treinado com admissões do Novo CAGED "
                        "(erro médio de cerca de R$ 300 no teste). Use como referência.\n"
                        "- **Peso nas contratações** é a fatia da ocupação nas admissões da área, entre as 40 ocupações cobertas pelo modelo."
                    )

# ==========================================
# ABA 2: RADAR REVERSO
# ==========================================
with tab2:
    st.subheader("Radar Reverso: onde há mais movimento de contratação?")
    st.caption("Dados do Novo CAGED (RS) no acumulado de 12 meses, por trimestre ou por mês.")

    periodos_disp = obter_periodos_disponiveis()
    f1, f2, f3 = st.columns(3)
    with f1:
        area_radar = st.selectbox("Área profissional:", list(SUBCATEGORIAS_POR_AREA.keys()))
    with f2:
        granularidade = st.radio("Escala temporal:", ["Acumulado 12 Meses", "Por Trimestre", "Mensal"], horizontal=True)
    with f3:
        if granularidade == "Acumulado 12 Meses":
            periodo_selecionado = st.selectbox("Período:", ["Últimos 12 Meses"])
        elif granularidade == "Por Trimestre":
            periodo_selecionado = st.select_slider("Trimestre:", options=periodos_disp["trimestres"],
                                                   value=periodos_disp["trimestres"][-1])
        else:
            periodo_selecionado = st.select_slider("Mês (AAAA-MM):", options=periodos_disp["meses"],
                                                   value=periodos_disp["meses"][-1])

    df_radar = pd.DataFrame(buscar_demanda_reversa(area_radar, granularidade, periodo_selecionado))

    if df_radar.empty:
        st.info("Sem dados para esse filtro.")
    else:
        df_radar["tamanho"] = (df_radar["admissoes"] if "admissoes" in df_radar.columns
                               else df_radar["saldo_liquido"]).clip(lower=1)
        fig_mapa = px.scatter_map(
            df_radar, lat="lat", lon="lon", size="tamanho", color="indice_aquecimento",
            hover_name="municipio",
            hover_data={"lat": False, "lon": False, "tamanho": False, "saldo_liquido": True,
                        "salario_medio_admissao": ":.2f", "indice_aquecimento": True},
            color_continuous_scale="Viridis", size_max=34, zoom=5.6, center={"lat": -30.2, "lon": -53.0},
            map_style="carto-darkmatter",
            title=f"Mapa de aquecimento — {area_radar} ({periodo_selecionado})",
            labels={"saldo_liquido": "Saldo de vagas", "salario_medio_admissao": "Salário médio (R$)",
                    "indice_aquecimento": "Índice de Aquecimento"},
        )
        fig_mapa.update_layout(height=420, margin={"r": 0, "t": 40, "l": 0, "b": 0})
        st.plotly_chart(fig_mapa, width="stretch")

        c1, c2 = st.columns([3, 2])
        with c1:
            fig_radar = px.bar(
                df_radar.head(15), x="municipio", y="indice_aquecimento", color="saldo_liquido",
                text="indice_aquecimento", title=f"Top 15 municípios mais aquecidos ({periodo_selecionado})",
                labels={"municipio": "", "indice_aquecimento": "Índice de Aquecimento (0-100)",
                        "saldo_liquido": "Saldo de vagas"},
            )
            st.plotly_chart(fig_radar, width="stretch")
        with c2:
            st.markdown(f"**Ranking por município ({periodo_selecionado})**")
            cols = ["municipio", "saldo_liquido", "salario_medio_admissao", "indice_aquecimento"]
            st.dataframe(
                df_radar[cols].rename(columns={"municipio": "Município", "saldo_liquido": "Saldo",
                                               "salario_medio_admissao": "Salário médio",
                                               "indice_aquecimento": "Índice"}),
                column_config={"Salário médio": st.column_config.NumberColumn(format="R$ %.2f")},
                width="stretch", hide_index=True,
            )
        st.caption("Índice de Aquecimento (0–100): 65% posição do município no saldo de vagas + 35% posição no "
                   "salário médio de admissão, dentro da mesma área e período.")

    st.divider()
    df_hist = pd.DataFrame(buscar_serie_historica_rs(area_radar))
    if not df_hist.empty:
        df_hist["Trimestre"] = df_hist.apply(lambda r: f"{r['periodo']}*" if r["parcial"] else r["periodo"], axis=1)
        h1, h2 = st.columns(2)
        with h1:
            fig_v = px.bar(df_hist, x="Trimestre", y="saldo_vagas", title=f"Saldo de vagas por trimestre — {area_radar}",
                           labels={"saldo_vagas": "Saldo de vagas"})
            fig_v.update_layout(height=300)
            st.plotly_chart(fig_v, width="stretch")
        with h2:
            fig_s = px.line(df_hist, x="Trimestre", y="salario_medio_admissao", markers=True,
                            title=f"Salário médio de admissão — {area_radar}",
                            labels={"salario_medio_admissao": "Salário médio (R$)"})
            fig_s.update_layout(height=300)
            st.plotly_chart(fig_s, width="stretch")
        st.caption("* Trimestre parcial: 2025-T2 tem só maio e junho; 2026-T2 tem só abril.")

    st.divider()
    e1, e2 = st.columns([3, 2])
    with e1:
        df_esc = pd.DataFrame(buscar_salario_escolaridade(area_radar))
        if not df_esc.empty:
            fig_esc = px.bar(df_esc, x="escolaridade", y="salario_estimado",
                             text=df_esc["salario_estimado"].apply(lambda v: f"R$ {v:,.0f}"),
                             title=f"Salário estimado por escolaridade — {area_radar}",
                             labels={"escolaridade": "", "salario_estimado": "Salário estimado (R$)"})
            fig_esc.update_layout(height=340)
            st.plotly_chart(fig_esc, width="stretch")
            st.caption("Estimativa do regressor para um perfil de 23 anos em Porto Alegre, ponderada pelas ocupações da área.")
    with e2:
        df_hier = pd.DataFrame(buscar_distribuicao_hierarquica_rs(area_radar))
        if not df_hier.empty:
            fig_hier = px.bar(
                df_hier, x="participacao_pct", y="nivel_hierarquico", orientation="h",
                text=df_hier["salario_medio"].apply(lambda x: f"R$ {x:,.0f}"),
                title=f"Admissões por nível hierárquico — {area_radar}",
                labels={"participacao_pct": "% das admissões da área", "nivel_hierarquico": ""},
            )
            fig_hier.update_layout(yaxis=dict(autorange="reversed"), height=340)
            st.plotly_chart(fig_hier, width="stretch")
            st.caption("Rótulo da barra: salário médio de entrada do nível.")

# ==========================================
# ABA 3: SOBRE O PROJETO
# ==========================================
with tab3:
    meta = carregar_metadados_modelos()
    mc, mr = meta.get("metricas_classificador", {}), meta.get("metricas_regressor", {})
    st.markdown("### Justificativa e alinhamento com a ODS 8")
    st.markdown(
        "* **Objetivo:** ODS 8 — Trabalho Decente e Crescimento Econômico, **meta 8.6**: reduzir a proporção "
        "de jovens sem emprego, educação ou formação.\n"
        "* **Fontes:** microdados do Novo CAGED (MTE) e diretório de municípios do IBGE, consultados no "
        "**Google BigQuery** via **Base dos Dados**; nomenclatura da **CBO 2002**.\n"
        "* **Machine Learning:** `RandomForestClassifier` (afinidade com 40 famílias CBO) e "
        "`RandomForestRegressor` (salário de entrada), com validação temporal: treino em 2025-T2 a 2026-T1 "
        "e teste em 2026-T2.\n"
        "* **IA generativa:** Google Gemini monta o plano de capacitação em formato estruturado.\n"
        "* **Ética:** o Modo Neutro faz a previsão para os dois sexos e usa a média. O modelo continua "
        "treinado com a variável sexo, então isso reduz, mas não elimina, o viés histórico."
    )
    if mc or mr:
        st.markdown("### Desempenho dos modelos (teste em 2026-T2)")
        a, b, c, d = st.columns(4)
        a.metric("Acurácia Top-1", f"{mc.get('acuracia_top1', 0) * 100:.1f}%")
        b.metric("Acurácia Top-5", f"{mc.get('acuracia_top5', 0) * 100:.1f}%")
        c.metric("F1 ponderado", f"{mc.get('f1_ponderado', 0):.3f}")
        d.metric("Erro médio do salário (MAE)", brl(mr.get("mae", 0)), help=f"R² = {mr.get('r2', 0):.3f}")
        st.caption("Métricas registradas na execução do pipeline (notebooks/Busca_CAGED.ipynb). "
                   "O teste usa a área real da ocupação como entrada, como acontece quando o usuário escolhe a área.")
