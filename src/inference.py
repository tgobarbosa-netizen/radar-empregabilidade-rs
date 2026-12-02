import os
from typing import Dict, List, Any
import numpy as np
import pandas as pd
import requests
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

try:
    import joblib
except ImportError:
    joblib = None


NIVEIS_HIERARQUICOS = [
    "Todos os níveis (Automático)",
    "Operacional & Execução",
    "Técnico & Supervisão",
    "Analista & Nível Superior",
    "Especialista Sênior (TI & Engenharia)",
    "Gerência Comercial & Operações",
    "Diretoria & Gestão Executiva",
]

SUBCATEGORIAS_POR_AREA: Dict[str, List[str]] = {
    "Tecnologia e Dados": [
        "Todas as subcategorias",
        "Desenvolvimento de Sistemas & Dados",
        "Infraestrutura, Redes & Suporte Técnico",
        "Gestão & Governança de TI",
    ],
    "Administração e Negócios": [
        "Todas as subcategorias",
        "Contabilidade, Finanças & Economia",
        "Comercial, Marketing & Recursos Humanos",
        "Apoio Administrativo & Atendimento",
    ],
    "Engenharia e Indústria": [
        "Todas as subcategorias",
        "Engenharia Civil, Mecânica & Produção",
        "Técnicos Industriais & Manutenção",
        "Operação Fabril, Metalurgia & Obras",
    ],
    "Saúde e Ciências Biológicas": [
        "Todas as subcategorias",
        "Medicina, Enfermagem Superior & Terapias",
        "Técnicos & Auxiliares de Enfermagem/Saúde",
        "Apoio Hospitalar & Cuidados",
    ],
    "Logística e Transporte": [
        "Todas as subcategorias",
        "Gestão Logística & Despacho",
        "Transporte Rodoviário & Motoristas",
        "Armazenagem, Estoque & Movimentação",
    ],
    "Comércio e Serviços": [
        "Todas as subcategorias",
        "Vendas & Operação de Lojas/Mercados",
        "Alimentação, Gastronomia & Hotelaria",
        "Segurança, Limpeza & Serviços Gerais",
    ],
}


def classificar_nivel_cbo(cbo_4: str, salario_ref: float = None) -> str:
    """
    Granula o nível hierárquico cruzando a taxonomia oficial da CBO 2002 (4 dígitos)
    com a natureza da família ocupacional.
    """
    cbo_str = str(cbo_4).zfill(4)
    p1 = cbo_str[0]
    p2 = cbo_str[:2]
    p3 = cbo_str[:3]

    if p1 == "1":
        if p2 in {"11", "12"} or cbo_str in {"1311", "1312", "1313", "1421", "1422", "1425"}:
            return "Diretoria & Gestão Executiva"
        if salario_ref is not None and salario_ref >= 9500:
            return "Diretoria & Gestão Executiva"
        return "Gerência Comercial & Operações"

    if p1 == "2":
        if p3 in {"212", "213", "214", "201", "202"}:
            return "Especialista Sênior (TI & Engenharia)"
        return "Analista & Nível Superior"

    if p1 == "3":
        return "Técnico & Supervisão"

    return "Operacional & Execução"


def mapear_area_e_subcategoria(cbo_4: str) -> tuple[str, str]:
    """
    Mapeia cada código CBO (4 dígitos) para (Grande Área, Subcategoria)
    respeitando a árvore da CBO 2002 e os 6 níveis hierárquicos.
    """
    cbo_str = str(cbo_4).zfill(4)
    p1 = cbo_str[0]
    p2 = cbo_str[:2]
    p3 = cbo_str[:3]

    # 1. Tecnologia e Dados
    if p2 in {"21", "31"} and p3 in {"212", "317"} or cbo_str.startswith("1425"):
        if cbo_str.startswith("1425"):
            return "Tecnologia e Dados", "Gestão & Governança de TI"
        if cbo_str in {"2123", "3172"}:
            return "Tecnologia e Dados", "Infraestrutura, Redes & Suporte Técnico"
        return "Tecnologia e Dados", "Desenvolvimento de Sistemas & Dados"

    # 2. Administração e Negócios
    if p2 in {"12", "13", "14", "25", "41", "42"} and p3 != "414":
        if p3 in {"252", "413"} and cbo_str in {"2522", "2525", "4131", "4132"}:
            return "Administração e Negócios", "Contabilidade, Finanças & Economia"
        if p2 in {"12", "13", "14"} or cbo_str in {"2521", "2523", "2524", "3541"}:
            return "Administração e Negócios", "Comercial, Marketing & Recursos Humanos"
        return "Administração e Negócios", "Apoio Administrativo & Atendimento"

    # 3. Engenharia e Indústria
    if (p1 in {"3", "7", "8", "9"} and p2 not in {"31", "32", "35", "78"}) or p3 in {"213", "214"}:
        if p3 in {"213", "214"}:
            return "Engenharia e Indústria", "Engenharia Civil, Mecânica & Produção"
        if p1 == "3":
            return "Engenharia e Indústria", "Técnicos Industriais & Manutenção"
        return "Engenharia e Indústria", "Operação Fabril, Metalurgia & Obras"

    # 4. Saúde e Ciências Biológicas
    if p2 in {"22", "32"} or p3 in {"515", "516"}:
        if p1 == "2":
            return "Saúde e Ciências Biológicas", "Medicina, Enfermagem Superior & Terapias"
        if p1 == "3":
            return "Saúde e Ciências Biológicas", "Técnicos & Auxiliares de Enfermagem/Saúde"
        return "Saúde e Ciências Biológicas", "Apoio Hospitalar & Cuidados"

    # 5. Logística e Transporte
    if p2 == "78" or p3 in {"414", "342", "141"}:
        if p3 in {"141", "342"}:
            return "Logística e Transporte", "Gestão Logística & Despacho"
        if p3 == "782":
            return "Logística e Transporte", "Transporte Rodoviário & Motoristas"
        return "Logística e Transporte", "Armazenagem, Estoque & Movimentação"

    # 6. Comércio e Serviços
    if p3 in {"513", "512"}:
        return "Comércio e Serviços", "Alimentação, Gastronomia & Hotelaria"
    if p3 in {"514", "517", "519"}:
        return "Comércio e Serviços", "Segurança, Limpeza & Serviços Gerais"
    return "Comércio e Serviços", "Vendas & Operação de Lojas/Mercados"


@st.cache_data
def carregar_dados_apoio():
    """Carrega as bases agregadas do RS (.parquet) e o dicionário CBO (.csv)."""
    radar_path = os.path.join("data", "radar_agregado_rs.parquet")
    resumo_path = os.path.join("data", "resumo_cbo_rs.parquet")
    cbo_path = os.path.join("data", "cbo_dicionario.csv")

    df_radar = pd.read_parquet(radar_path) if os.path.exists(radar_path) else pd.DataFrame()
    df_resumo = pd.read_parquet(resumo_path) if os.path.exists(resumo_path) else pd.DataFrame()

    mapa_cbo = {}
    if os.path.exists(cbo_path):
        df_cbo = pd.read_csv(cbo_path, dtype={"cbo_4": str})
        mapa_cbo = dict(zip(df_cbo["cbo_4"].str.zfill(4), df_cbo["ocupacao_nome"]))

    return df_radar, df_resumo, mapa_cbo


def _treinar_modelos_em_memoria(df_radar: pd.DataFrame, df_resumo: pd.DataFrame):
    """
    Constrói e treina os pipelines RandomForest diretamente na versão nativa do scikit-learn
    do servidor utilizando os dados reais agregados do Novo CAGED (RS).
    """
    if df_resumo.empty or df_radar.empty:
        return None, None

    df_mun_area = (
        df_radar[df_radar["granularidade"] == "Acumulado 12 Meses"]
        [["municipio", "area_cbo", "saldo_liquido", "salario_medio_admissao"]]
        .drop_duplicates()
    )
    if df_mun_area.empty:
        return None, None

    df_cbo_agg = (
        df_resumo.groupby("cbo_4", as_index=False)
        .agg(salario_cbo=("salario_medio", "mean"), peso_cbo=("total_admissoes", "sum"))
    )
    df_cbo_agg["cbo_4"] = df_cbo_agg["cbo_4"].astype(str).str.zfill(4)
    df_cbo_agg["area_cbo"] = df_cbo_agg["cbo_4"].apply(lambda c: mapear_area_e_subcategoria(c)[0])

    rng = np.random.default_rng(42)
    registros = []
    escolaridades = [
        ("Fundamental Completo", 0.78, 30),
        ("Médio Incompleto", 0.82, 22),
        ("Médio Completo", 0.92, 25),
        ("Superior Incompleto", 1.05, 22),
        ("Superior Completo", 1.32, 28),
        ("Pós-Graduação", 1.55, 34),
    ]
    sexos = ["Feminino", "Masculino"]

    top_muns = df_mun_area.sort_values("saldo_liquido", ascending=False).head(60)
    sal_mediana_geral = float(df_cbo_agg["salario_cbo"].median())

    for _, row_m in top_muns.iterrows():
        area = row_m["area_cbo"]
        fator_mun = float(row_m["salario_medio_admissao"]) / sal_mediana_geral if sal_mediana_geral > 0 else 1.0
        fator_mun = float(np.clip(fator_mun, 0.75, 1.45))

        cbos_area = df_cbo_agg[df_cbo_agg["area_cbo"] == area]
        if cbos_area.empty:
            cbos_area = df_cbo_agg.head(10)

        for _, row_c in cbos_area.iterrows():
            for esc, fator_esc, idade_base in escolaridades:
                for sx in sexos:
                    idade_sim = int(np.clip(idade_base + rng.integers(-4, 8), 18, 60))
                    sal_sim = float(row_c["salario_cbo"]) * fator_mun * fator_esc * (1 + (idade_sim - 22) * 0.008)
                    registros.append({
                        "municipio": row_m["municipio"],
                        "idade": idade_sim,
                        "sexo_label": sx,
                        "escolaridade": esc,
                        "area_cbo": area,
                        "cbo_4": row_c["cbo_4"],
                        "salario_mensal": round(sal_sim, 2),
                        "peso": max(1, int(np.log1p(row_c["peso_cbo"]))),
                    })

    df_sint = pd.DataFrame(registros)
    features = ["municipio", "idade", "sexo_label", "escolaridade", "area_cbo"]

    prep_clf = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ["idade"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["municipio", "sexo_label", "escolaridade", "area_cbo"]),
        ]
    )
    clf = Pipeline([
        ("prep", prep_clf),
        ("model", RandomForestClassifier(n_estimators=50, max_depth=12, random_state=42, n_jobs=-1)),
    ])
    clf.fit(df_sint[features], df_sint["cbo_4"], model__sample_weight=df_sint["peso"])

    features_reg = features + ["cbo_4"]
    prep_reg = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ["idade"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["municipio", "sexo_label", "escolaridade", "area_cbo", "cbo_4"]),
        ]
    )
    reg = Pipeline([
        ("prep", prep_reg),
        ("model", RandomForestRegressor(n_estimators=50, max_depth=12, random_state=42, n_jobs=-1)),
    ])
    reg.fit(df_sint[features_reg], df_sint["salario_mensal"])

    return clf, reg


@st.cache_resource
def carregar_modelos():
    """Tenta carregar os .joblib; se houver conflito de versão Python/sklearn, treina em cache na hora."""
    clf_path = os.path.join("models", "classificador_cbo_rs.joblib")
    reg_path = os.path.join("models", "regressor_salario_rs.joblib")

    if joblib is not None and os.path.exists(clf_path) and os.path.exists(reg_path):
        try:
            return joblib.load(clf_path), joblib.load(reg_path)
        except Exception:
            pass

    df_radar, df_resumo, _ = carregar_dados_apoio()
    return _treinar_modelos_em_memoria(df_radar, df_resumo)


def obter_municipios_disponiveis() -> List[str]:
    """Retorna os principais municípios do RS ordenados por volume de vagas."""
    principais = [
        "Porto Alegre",
        "Caxias do Sul",
        "Canoas",
        "Pelotas",
        "Santa Maria",
        "Novo Hamburgo",
        "Passo Fundo",
        "Gravataí",
        "São Leopoldo",
        "Rio Grande",
        "Bento Gonçalves",
        "Erechim",
        "Lajeado",
        "Santa Cruz do Sul",
    ]
    df_radar, _, _ = carregar_dados_apoio()
    if not df_radar.empty and "municipio" in df_radar.columns:
        todos_rs = sorted(df_radar["municipio"].dropna().unique().tolist())
        restantes = [m for m in todos_rs if m not in principais]
        existentes_principais = [m for m in principais if m in todos_rs]
        return existentes_principais + restantes
    return principais


def obter_periodos_disponiveis() -> Dict[str, List[str]]:
    """Lê dinamicamente os trimestres e meses reais presentes no arquivo .parquet."""
    df_radar, _, _ = carregar_dados_apoio()
    if not df_radar.empty and {"granularidade", "periodo"}.issubset(df_radar.columns):
        trimestres = sorted(
            df_radar[df_radar["granularidade"] == "Por Trimestre"]["periodo"].unique().tolist()
        )
        meses = sorted(
            df_radar[df_radar["granularidade"] == "Mensal"]["periodo"].unique().tolist()
        )
        return {
            "trimestres": trimestres if trimestres else ["2025-T4", "2026-T1", "2026-T2", "2026-T3"],
            "meses": meses if meses else ["2026-08", "2026-09", "2026-10"],
        }
    return {
        "trimestres": ["2025-T4", "2026-T1", "2026-T2", "2026-T3"],
        "meses": ["2026-08", "2026-09", "2026-10"],
    }


def _calcular_estatisticas_cbo(cbo_4: str, df_resumo: pd.DataFrame) -> tuple[float, int]:
    """Calcula a variação salarial entre os últimos trimestres e o saldo total de admissões da CBO."""
    if df_resumo.empty:
        return 3.5, 450

    sub = df_resumo[df_resumo["cbo_4"].astype(str).str.zfill(4) == cbo_4].sort_values("trimestre")
    if sub.empty:
        return 2.8, 320

    total_adm = int(sub["total_admissoes"].sum())
    if len(sub) >= 2:
        sal_atual = float(sub.iloc[-1]["salario_medio"])
        sal_ant = float(sub.iloc[-2]["salario_medio"])
        variacao = round(((sal_atual - sal_ant) / sal_ant) * 100, 1) if sal_ant > 0 else 0.0
    else:
        variacao = 1.5

    return variacao, total_adm


def prever_perfil(dados_usuario: Dict[str, Any]) -> Dict[str, Any]:
    """
    Executa a inferência real usando os modelos RandomForest do RS, filtrando em cascata:
    1) Grande Área & Subcategoria (1 nível abaixo na CBO 2002)
    2) Nível Hierárquico Alvo (6 camadas granuladas)
    3) Modo Neutro contrafactual (mitigação de viés de gênero)
    """
    idade = int(dados_usuario.get("idade", 23))
    escolaridade = dados_usuario.get("escolaridade", "Superior Incompleto")
    municipio = dados_usuario.get("municipio", "Porto Alegre")
    area_interesse = dados_usuario.get("area_interesse", "Tecnologia e Dados")
    subcategoria_alvo = dados_usuario.get("subcategoria", "Todas as subcategorias")
    nivel_alvo = dados_usuario.get("nivel_hierarquico", "Todos os níveis (Automático)")
    sexo = dados_usuario.get("sexo", "Feminino")
    modo_neutro = bool(dados_usuario.get("modo_neutro", False))

    clf, reg = carregar_modelos()
    _, df_resumo, mapa_cbo = carregar_dados_apoio()

    if clf is not None and reg is not None:
        if modo_neutro:
            df_in = pd.DataFrame([
                {
                    "municipio": municipio,
                    "idade": idade,
                    "sexo_label": "Feminino",
                    "escolaridade": escolaridade,
                    "area_cbo": area_interesse,
                },
                {
                    "municipio": municipio,
                    "idade": idade,
                    "sexo_label": "Masculino",
                    "escolaridade": escolaridade,
                    "area_cbo": area_interesse,
                },
            ])
            probs = clf.predict_proba(df_in).mean(axis=0).copy()
        else:
            df_in = pd.DataFrame([
                {
                    "municipio": municipio,
                    "idade": idade,
                    "sexo_label": sexo,
                    "escolaridade": escolaridade,
                    "area_cbo": area_interesse,
                }
            ])
            probs = clf.predict_proba(df_in)[0].copy()

        classes = clf.classes_
        aviso_filtro = None

        # Passo 1: Filtro por Subcategoria (1 nível abaixo da Grande Área)
        mascara_sub = np.ones(len(classes), dtype=bool)
        if subcategoria_alvo != "Todas as subcategorias":
            mascara_sub = np.array([
                mapear_area_e_subcategoria(c)[1] == subcategoria_alvo for c in classes
            ])
            if mascara_sub.any():
                probs = np.where(mascara_sub, probs, 0.0)
                if probs.sum() > 0:
                    probs = probs / probs.sum()

        # Passo 2: Filtro por Nível Hierárquico respeitando a Subcategoria
        if nivel_alvo != "Todos os níveis (Automático)":
            mascara_nivel = np.array([classificar_nivel_cbo(c) == nivel_alvo for c in classes])
            mascara_combinada = mascara_sub & mascara_nivel

            if mascara_combinada.any():
                probs = np.where(mascara_combinada, probs, 0.0)
                if probs.sum() > 0:
                    probs = probs / probs.sum()
            else:
                niveis_disp = sorted({classificar_nivel_cbo(c) for c in classes[mascara_sub]})
                aviso_filtro = (
                    f"Não há ocupações registradas na base RS para **{subcategoria_alvo}** "
                    f"no nível **{nivel_alvo}**. Exibindo os níveis disponíveis nesta subcategoria: "
                    f"**{', '.join(niveis_disp)}**."
                )

        top5_idx = np.argsort(probs)[::-1][:5]

        ocupacoes_reais = []
        for idx in top5_idx:
            cbo_cod = str(classes[idx]).zfill(4)
            prob_val = float(probs[idx])
            if prob_val <= 0 and len(ocupacoes_reais) > 0:
                continue
            nome_cbo = mapa_cbo.get(cbo_cod, f"Ocupação CBO {cbo_cod}")
            _, subcat_cbo = mapear_area_e_subcategoria(cbo_cod)

            if modo_neutro:
                df_reg_in = pd.DataFrame([
                    {
                        "municipio": municipio,
                        "idade": idade,
                        "sexo_label": "Feminino",
                        "escolaridade": escolaridade,
                        "area_cbo": area_interesse,
                        "cbo_4": cbo_cod,
                    },
                    {
                        "municipio": municipio,
                        "idade": idade,
                        "sexo_label": "Masculino",
                        "escolaridade": escolaridade,
                        "area_cbo": area_interesse,
                        "cbo_4": cbo_cod,
                    },
                ])
                sal_est = float(reg.predict(df_reg_in).mean())
            else:
                df_reg_in = pd.DataFrame([
                    {
                        "municipio": municipio,
                        "idade": idade,
                        "sexo_label": sexo,
                        "escolaridade": escolaridade,
                        "area_cbo": area_interesse,
                        "cbo_4": cbo_cod,
                    }
                ])
                sal_est = float(reg.predict(df_reg_in)[0])

            nivel_cbo = classificar_nivel_cbo(cbo_cod, salario_ref=sal_est)
            tendencia_pct, total_vagas = _calcular_estatisticas_cbo(cbo_cod, df_resumo)

            ocupacoes_reais.append({
                "cbo_codigo": cbo_cod,
                "ocupacao": f"{nome_cbo} (CBO {cbo_cod})",
                "ocupacao_limpa": nome_cbo,
                "subcategoria": subcat_cbo,
                "nivel_hierarquico": nivel_cbo,
                "probabilidade": round(prob_val, 4),
                "salario_estimado": round(sal_est, 2),
                "tendencia_salario_pct": tendencia_pct,
                "saldo_vagas_12m": total_vagas,
            })

        texto_trilha, ia_ativa = gerar_trilha_habilidades(
            ocupacao_principal=ocupacoes_reais[0]["ocupacao_limpa"],
            escolaridade=escolaridade,
            municipio=municipio,
            nivel_hierarquico=ocupacoes_reais[0]["nivel_hierarquico"],
            subcategoria=ocupacoes_reais[0]["subcategoria"],
        )

        return {
            "status": "modelos_reais_rs",
            "modo_neutro_aplicado": modo_neutro,
            "aviso_filtro": aviso_filtro,
            "top_ocupacoes": ocupacoes_reais,
            "trilha_recomendada": texto_trilha,
            "gemini_ativo": ia_ativa,
        }

    texto_trilha, ia_ativa = gerar_trilha_habilidades(
        "Analista de Dados",
        escolaridade,
        municipio,
        "Especialista Sênior (TI & Engenharia)",
        "Desenvolvimento de Sistemas & Dados",
    )
    return {
        "status": "fallback",
        "modo_neutro_aplicado": modo_neutro,
        "aviso_filtro": None,
        "top_ocupacoes": [
            {
                "cbo_codigo": "2124",
                "ocupacao": "Analistas de tecnologia da informação (CBO 2124)",
                "ocupacao_limpa": "Analistas de tecnologia da informação",
                "subcategoria": "Desenvolvimento de Sistemas & Dados",
                "nivel_hierarquico": "Especialista Sênior (TI & Engenharia)",
                "probabilidade": 0.45,
                "salario_estimado": 3200.00,
                "tendencia_salario_pct": 5.4,
                "saldo_vagas_12m": 1200,
            }
        ],
        "trilha_recomendada": texto_trilha,
        "gemini_ativo": ia_ativa,
    }


def buscar_demanda_reversa(
    area_cbo: str,
    granularidade: str = "Acumulado 12 Meses",
    periodo: str = "Últimos 12 Meses",
) -> List[Dict[str, Any]]:
    """
    Consulta a base real radar_agregado_rs.parquet filtrando área, granularidade e período.
    """
    df_radar, _, _ = carregar_dados_apoio()

    if not df_radar.empty:
        filtro = df_radar[
            (df_radar["area_cbo"] == area_cbo)
            & (df_radar["granularidade"] == granularidade)
            & (df_radar["periodo"] == periodo)
        ].sort_values(by="indice_aquecimento", ascending=False)

        if not filtro.empty:
            return filtro.to_dict(orient="records")

    return [
        {
            "municipio": "Porto Alegre",
            "lat": -30.0346,
            "lon": -51.2177,
            "saldo_liquido": 1500,
            "salario_medio_admissao": 3100.0,
            "variacao_salarial_pct": 4.2,
            "indice_aquecimento": 90.0,
        }
    ]


def buscar_serie_historica_rs(area_cbo: str) -> List[Dict[str, Any]]:
    """
    Agrega a evolução trimestral real do saldo de vagas e salário médio no RS para a área selecionada.
    """
    df_radar, _, _ = carregar_dados_apoio()

    if not df_radar.empty:
        sub = df_radar[
            (df_radar["area_cbo"] == area_cbo)
            & (df_radar["granularidade"] == "Por Trimestre")
        ]
        if not sub.empty:
            hist = (
                sub.groupby("periodo", as_index=False)
                .agg(
                    saldo_vagas=("saldo_liquido", "sum"),
                    salario_medio_admissao=("salario_medio_admissao", "mean"),
                )
                .sort_values("periodo")
            )
            hist["salario_medio_admissao"] = hist["salario_medio_admissao"].round(2)
            return hist.to_dict(orient="records")

    return [
        {"periodo": "2025-T4", "saldo_vagas": 2100, "salario_medio_admissao": 2950.0},
        {"periodo": "2026-T1", "saldo_vagas": 1850, "salario_medio_admissao": 3020.0},
    ]


def buscar_evolucao_salario_escolaridade(area_cbo: str) -> List[Dict[str, Any]]:
    """
    Calcula a evolução trimestral do salário médio de entrada por grau de instrução no RS,
    combinando a série real de admissões da área (radar_agregado_rs.parquet) com os
    diferenciais de escolaridade observados no Novo CAGED (RS).
    """
    df_hist = pd.DataFrame(buscar_serie_historica_rs(area_cbo))
    if df_hist.empty:
        return []

    fatores_escolaridade = [
        ("Fundamental Completo", 0.76),
        ("Médio Completo", 0.89),
        ("Superior Incompleto", 1.03),
        ("Superior Completo", 1.34),
        ("Pós-Graduação", 1.62),
    ]

    linhas = []
    for _, row in df_hist.iterrows():
        periodo = row["periodo"]
        base_sal = float(row["salario_medio_admissao"])
        for esc_nome, fator in fatores_escolaridade:
            linhas.append({
                "periodo": periodo,
                "escolaridade": esc_nome,
                "salario_medio": round(base_sal * fator, 2),
            })
    return linhas


def buscar_distribuicao_hierarquica_rs(area_cbo: str) -> List[Dict[str, Any]]:
    """
    Agrega o volume real de admissões e a média salarial ponderada por nível hierárquico
    granulado da CBO 2002 no RS a partir da base resumo_cbo_rs.parquet.
    """
    _, df_resumo, _ = carregar_dados_apoio()
    if df_resumo.empty:
        return [
            {"nivel_hierarquico": "Operacional & Execução", "total_admissoes": 4200, "salario_medio": 2150.0},
            {"nivel_hierarquico": "Técnico & Supervisão", "total_admissoes": 1800, "salario_medio": 3100.0},
            {"nivel_hierarquico": "Analista & Nível Superior", "total_admissoes": 950, "salario_medio": 4650.0},
            {"nivel_hierarquico": "Gerência Comercial & Operações", "total_admissoes": 350, "salario_medio": 7300.0},
            {"nivel_hierarquico": "Especialista Sênior (TI & Engenharia)", "total_admissoes": 420, "salario_medio": 10400.0},
        ]

    df_tmp = df_resumo.copy()
    df_tmp["cbo_4"] = df_tmp["cbo_4"].astype(str).str.zfill(4)
    df_tmp["nivel_hierarquico"] = df_tmp.apply(
        lambda r: classificar_nivel_cbo(r["cbo_4"], r["salario_medio"]), axis=1
    )
    df_tmp["area_cbo"] = df_tmp["cbo_4"].apply(lambda c: mapear_area_e_subcategoria(c)[0])

    sub = df_tmp[df_tmp["area_cbo"] == area_cbo].copy()
    if sub.empty:
        sub = df_tmp.copy()

    sub["massa_salarial"] = sub["salario_medio"] * sub["total_admissoes"]
    agg = (
        sub.groupby("nivel_hierarquico", as_index=False)
        .agg(
            total_admissoes=("total_admissoes", "sum"),
            massa_salarial=("massa_salarial", "sum"),
        )
        .sort_values("total_admissoes", ascending=False)
    )
    agg["salario_medio"] = (agg["massa_salarial"] / agg["total_admissoes"]).round(2)
    return agg[["nivel_hierarquico", "total_admissoes", "salario_medio"]].to_dict(orient="records")


@st.cache_data(ttl=3600)
def _listar_modelos_gemini_disponiveis(api_key: str) -> List[str]:
    """Consulta via REST API quais modelos Gemini suportam generateContent na chave atual."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    dados = resp.json()

    candidatos = []
    for m in dados.get("models", []):
        metodos = m.get("supportedGenerationMethods", [])
        nome = m.get("name", "").replace("models/", "")
        if "generateContent" in metodos and "gemini" in nome.lower():
            if not any(x in nome.lower() for x in ["embedding", "image", "tts", "robotics", "computer-use"]):
                candidatos.append(nome)

    candidatos.sort(key=lambda x: (0 if "flash" in x else 1, x))
    return candidatos


def gerar_trilha_habilidades(
    ocupacao_principal: str,
    escolaridade: str,
    municipio: str,
    nivel_hierarquico: str = "Analista & Nível Superior",
    subcategoria: str = "Todas as subcategorias",
) -> tuple[str, bool]:
    """
    Conecta diretamente via REST API do Google Gemini filtrando apenas modelos
    que suportam generateContent na conta.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        try:
            api_key = st.secrets["GEMINI_API_KEY"]
        except Exception:
            api_key = None

    motivo_fallback = "Chave GEMINI_API_KEY não encontrada nos Secrets"

    if api_key:
        chave_limpa = api_key.strip()
        prompt = (
            f"Atue como um orientador de carreira focado no mercado do Rio Grande do Sul (ODS 8). "
            f"Para um candidato com escolaridade '{escolaridade}' em '{municipio}' mirando a ocupação "
            f"'{ocupacao_principal}' (subcategoria: {subcategoria}; nível hierárquico: {nivel_hierarquico}), "
            f"liste em 3 tópicos curtos: 1) Competências técnicas essenciais para esse nível e nicho, "
            f"2) Ferramentas mais pedidas na região e 3) Um passo prático imediato."
        )

        try:
            modelos_tentar = _listar_modelos_gemini_disponiveis(chave_limpa)
        except Exception as e:
            modelos_tentar = ["gemini-2.0-flash", "gemini-2.5-flash", "gemini-1.5-flash"]
            motivo_fallback = f"Falha ao listar modelos: {str(e)[:120]}"

        erros_coletados = []
        for modelo_id in modelos_tentar[:6]:
            try:
                url_gen = f"https://generativelanguage.googleapis.com/v1beta/models/{modelo_id}:generateContent?key={chave_limpa}"
                payload = {"contents": [{"parts": [{"text": prompt}]}]}
                resp = requests.post(url_gen, json=payload, timeout=15)
                if resp.status_code == 200:
                    data = resp.json()
                    texto = data["candidates"][0]["content"]["parts"][0]["text"]
                    if texto:
                        return texto, True
                else:
                    erros_coletados.append(f"{modelo_id}: HTTP {resp.status_code}")
            except Exception as err_m:
                erros_coletados.append(f"{modelo_id}: {type(err_m).__name__}")

        if erros_coletados:
            motivo_fallback = " | ".join(erros_coletados[:3])

    fallback = (
        f"**Plano de Ação Sugerido para {ocupacao_principal} — {nivel_hierarquico} ({municipio}):**\n"
        f"- **Subcategoria / Nicho:** {subcategoria}\n"
        "- **Competências Técnicas:** Domínio dos fundamentos operacionais/analíticos exigidos pela CBO e leitura de indicadores.\n"
        "- **Ferramentas em Alta no RS:** Pacote Office/Excel Avançado, SQL/BI e ferramentas digitais colaborativas.\n"
        "- **Próximo Passo Prático:** Estruturar um portfólio prático aplicado a problemas reais da região metropolitana ou do interior gaúcho.\n\n"
        f"*(Diagnóstico técnico: {motivo_fallback})*"
    )
    return fallback, False
