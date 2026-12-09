import html
import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.cbo_areas import (
    AREAS_SUBCATEGORIAS,
    NIVEIS_HIERARQUICOS,
    TODAS_SUBCATEGORIAS,
    TODOS_NIVEIS,
    area_cbo_legado,
    area_por_versao,
    area_subcategoria_cbo,
    classificar_nivel_cbo,
)

try:
    import joblib
except ImportError:  # pragma: no cover
    joblib = None

log = logging.getLogger("radar")

# Mantido por compatibilidade com app.py: {área: ["Todas as subcategorias", ...]}
SUBCATEGORIAS_POR_AREA: Dict[str, List[str]] = {
    area: [TODAS_SUBCATEGORIAS] + subs for area, subs in AREAS_SUBCATEGORIAS.items()
}

# Trimestres com os 3 meses completos na base (05/2025 a 04/2026).
# 2025-T2 (só mai-jun) e 2026-T2 (só abr) são parciais.
TRIMESTRES_PARCIAIS = {"2025-T2", "2026-T2"}


# ==============================================================================
# Carga de dados e modelos
# ==============================================================================
@st.cache_data
def carregar_dados_apoio():
    """Carrega as bases agregadas do RS (.parquet) e o dicionário CBO (.csv)."""
    radar_path = os.path.join("data", "radar_agregado_rs.parquet")
    resumo_path = os.path.join("data", "resumo_cbo_rs.parquet")
    cbo_path = os.path.join("data", "cbo_dicionario.csv")

    df_radar = pd.read_parquet(radar_path) if os.path.exists(radar_path) else pd.DataFrame()
    df_resumo = pd.read_parquet(resumo_path) if os.path.exists(resumo_path) else pd.DataFrame()
    if not df_resumo.empty:
        df_resumo["cbo_4"] = df_resumo["cbo_4"].astype(str).str.zfill(4)

    mapa_cbo = {}
    if os.path.exists(cbo_path):
        df_cbo = pd.read_csv(cbo_path, dtype={"cbo_4": str})
        mapa_cbo = dict(zip(df_cbo["cbo_4"].str.zfill(4), df_cbo["ocupacao_nome"]))

    return df_radar, df_resumo, mapa_cbo


@st.cache_data
def carregar_metadados_modelos() -> Dict[str, Any]:
    """Lê models/metadata.json (versão do mapeamento de áreas usada no treino e métricas)."""
    caminho = os.path.join("models", "metadata.json")
    if os.path.exists(caminho):
        with open(caminho, encoding="utf-8") as f:
            return json.load(f)
    return {"mapeamento_area": "legado"}


def _treinar_modelos_em_memoria(df_radar: pd.DataFrame, df_resumo: pd.DataFrame):
    """
    CONTINGÊNCIA: só é usado se os .joblib não puderem ser carregados.
    Treina modelos com dados SIMULADOS a partir das bases agregadas.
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

    df_cbo_agg = df_resumo.groupby("cbo_4", as_index=False).agg(
        salario_cbo=("salario_medio", "mean"), peso_cbo=("total_admissoes", "sum")
    )
    df_cbo_agg["area_cbo"] = df_cbo_agg["cbo_4"].apply(area_cbo_legado)

    rng = np.random.default_rng(42)
    escolaridades = [
        ("Fundamental Completo", 0.78, 30),
        ("Médio Incompleto", 0.82, 22),
        ("Médio Completo", 0.92, 25),
        ("Superior Incompleto", 1.05, 22),
        ("Superior Completo", 1.32, 28),
        ("Pós-Graduação", 1.55, 34),
    ]
    registros = []
    top_muns = df_mun_area.sort_values("saldo_liquido", ascending=False).head(60)
    sal_mediana_geral = float(df_cbo_agg["salario_cbo"].median())

    for _, row_m in top_muns.iterrows():
        fator_mun = float(np.clip(float(row_m["salario_medio_admissao"]) / sal_mediana_geral, 0.75, 1.45))
        cbos_area = df_cbo_agg[df_cbo_agg["area_cbo"] == row_m["area_cbo"]]
        if cbos_area.empty:
            cbos_area = df_cbo_agg.head(10)
        for _, row_c in cbos_area.iterrows():
            for esc, fator_esc, idade_base in escolaridades:
                for sx in ["Feminino", "Masculino"]:
                    idade_sim = int(np.clip(idade_base + rng.integers(-4, 8), 18, 60))
                    sal_sim = float(row_c["salario_cbo"]) * fator_mun * fator_esc * (1 + (idade_sim - 22) * 0.008)
                    registros.append({
                        "municipio": row_m["municipio"], "idade": idade_sim, "sexo_label": sx,
                        "escolaridade": esc, "area_cbo": row_c["area_cbo"], "cbo_4": row_c["cbo_4"],
                        "salario_mensal": round(sal_sim, 2),
                    })

    df_sint = pd.DataFrame(registros)
    features = ["municipio", "idade", "sexo_label", "escolaridade", "area_cbo"]

    def _prep(cols_cat):
        return ColumnTransformer([
            ("num", StandardScaler(), ["idade"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cols_cat),
        ])

    clf = Pipeline([("prep", _prep(features[:1] + features[2:])),
                    ("model", RandomForestClassifier(n_estimators=50, max_depth=12, random_state=42, n_jobs=-1))])
    clf.fit(df_sint[features], df_sint["cbo_4"])
    reg = Pipeline([("prep", _prep(features[:1] + features[2:] + ["cbo_4"])),
                    ("model", RandomForestRegressor(n_estimators=50, max_depth=12, random_state=42, n_jobs=-1))])
    reg.fit(df_sint[features + ["cbo_4"]], df_sint["salario_mensal"])
    return clf, reg


@st.cache_resource
def carregar_modelos() -> Tuple[Any, Any, str]:
    """Carrega os .joblib. Devolve (classificador, regressor, origem)."""
    clf_path = os.path.join("models", "classificador_cbo_rs.joblib")
    reg_path = os.path.join("models", "regressor_salario_rs.joblib")

    if joblib is not None and os.path.exists(clf_path) and os.path.exists(reg_path):
        try:
            return joblib.load(clf_path), joblib.load(reg_path), "joblib"
        except Exception as e:  # noqa: BLE001
            log.error("Falha ao carregar modelos .joblib: %s", e)

    df_radar, df_resumo, _ = carregar_dados_apoio()
    clf, reg = _treinar_modelos_em_memoria(df_radar, df_resumo)
    return clf, reg, "contingencia"


def _versao_mapeamento(origem: str) -> str:
    if origem == "contingencia":
        return "legado"
    return carregar_metadados_modelos().get("mapeamento_area", "legado")


# ==============================================================================
# Opções dinâmicas para a interface
# ==============================================================================
def _cbos_do_modelo() -> List[str]:
    clf, _, _ = carregar_modelos()
    if clf is not None:
        return [str(c).zfill(4) for c in clf.classes_]
    _, df_resumo, _ = carregar_dados_apoio()
    return sorted(df_resumo["cbo_4"].unique()) if not df_resumo.empty else []


def obter_subcategorias(area: str) -> List[str]:
    """Só as subcategorias que têm pelo menos uma ocupação coberta pelo modelo."""
    presentes = {area_subcategoria_cbo(c)[1] for c in _cbos_do_modelo() if area_subcategoria_cbo(c)[0] == area}
    return [TODAS_SUBCATEGORIAS] + [s for s in AREAS_SUBCATEGORIAS[area] if s in presentes]


def obter_niveis(area: str, subcategoria: str) -> List[str]:
    """Só os níveis hierárquicos que existem na área/subcategoria escolhida."""
    niveis = set()
    for c in _cbos_do_modelo():
        a, s = area_subcategoria_cbo(c)
        if a == area and (subcategoria == TODAS_SUBCATEGORIAS or s == subcategoria):
            niveis.add(classificar_nivel_cbo(c))
    return [TODOS_NIVEIS] + [n for n in NIVEIS_HIERARQUICOS[1:] if n in niveis]


def obter_municipios_disponiveis() -> List[str]:
    """Principais municípios do RS primeiro, depois os demais em ordem alfabética."""
    principais = [
        "Porto Alegre", "Caxias do Sul", "Canoas", "Pelotas", "Santa Maria", "Novo Hamburgo",
        "Passo Fundo", "Gravataí", "São Leopoldo", "Rio Grande", "Bento Gonçalves", "Erechim",
        "Lajeado", "Santa Cruz do Sul",
    ]
    df_radar, _, _ = carregar_dados_apoio()
    if not df_radar.empty and "municipio" in df_radar.columns:
        todos_rs = sorted(df_radar["municipio"].dropna().unique().tolist())
        return [m for m in principais if m in todos_rs] + [m for m in todos_rs if m not in principais]
    return principais


def obter_periodos_disponiveis() -> Dict[str, List[str]]:
    """Lê os trimestres e meses presentes no .parquet."""
    df_radar, _, _ = carregar_dados_apoio()
    padrao = {
        "trimestres": ["2025-T2", "2025-T3", "2025-T4", "2026-T1", "2026-T2"],
        "meses": [f"2025-{m:02d}" for m in range(5, 13)] + [f"2026-{m:02d}" for m in range(1, 5)],
    }
    if df_radar.empty or not {"granularidade", "periodo"}.issubset(df_radar.columns):
        return padrao
    tri = sorted(df_radar.loc[df_radar["granularidade"] == "Por Trimestre", "periodo"].unique().tolist())
    mes = sorted(df_radar.loc[df_radar["granularidade"] == "Mensal", "periodo"].unique().tolist())
    return {"trimestres": tri or padrao["trimestres"], "meses": mes or padrao["meses"]}


# ==============================================================================
# Estatísticas por ocupação e KPIs por área
# ==============================================================================
def _resumo_com_area() -> pd.DataFrame:
    _, df_resumo, mapa_cbo = carregar_dados_apoio()
    if df_resumo.empty:
        return df_resumo
    df = df_resumo.copy()
    df["area"] = df["cbo_4"].apply(lambda c: area_subcategoria_cbo(c)[0])
    df["ocupacao"] = df["cbo_4"].map(mapa_cbo).fillna("Ocupação CBO " + df["cbo_4"])
    return df


def _trimestres_completos(df: pd.DataFrame) -> List[str]:
    return sorted(t for t in df["trimestre"].unique() if t not in TRIMESTRES_PARCIAIS)


def _variacao_salarial(df: pd.DataFrame) -> Optional[float]:
    """Variação % do salário médio de admissão entre os dois últimos trimestres completos."""
    tri = _trimestres_completos(df)
    if len(tri) < 2:
        return None
    def media(t):
        sub = df[df["trimestre"] == t]
        peso = sub["total_admissoes"].sum()
        return float((sub["salario_medio"] * sub["total_admissoes"]).sum() / peso) if peso else None
    atual, anterior = media(tri[-1]), media(tri[-2])
    if not atual or not anterior:
        return None
    return round((atual - anterior) / anterior * 100, 1)


def _estatisticas_cbo(cbo_4: str) -> Dict[str, Any]:
    df = _resumo_com_area()
    if df.empty:
        return {"tendencia_salario_pct": None, "participacao_area_pct": None, "salario_observado": None}
    sub = df[df["cbo_4"] == cbo_4]
    if sub.empty:
        return {"tendencia_salario_pct": None, "participacao_area_pct": None, "salario_observado": None}
    area = sub["area"].iloc[0]
    total_area = df.loc[df["area"] == area, "total_admissoes"].sum()
    adm = sub["total_admissoes"].sum()
    return {
        "tendencia_salario_pct": _variacao_salarial(sub),
        "participacao_area_pct": round(adm / total_area * 100, 1) if total_area else None,
        "salario_observado": round(float((sub["salario_medio"] * sub["total_admissoes"]).sum() / adm), 2) if adm else None,
    }


def calcular_kpis_area(area: str) -> Dict[str, Any]:
    """
    KPIs da Grande Área para os cards da página inicial.
    Base: resumo_cbo_rs.parquet (amostra de admissões das 40 ocupações mais frequentes no RS,
    05/2025 a 04/2026). Por ser amostra, mostramos proporções e médias, não contagens absolutas.
    """
    df = _resumo_com_area()
    if df.empty:
        return {}
    total_geral = df["total_admissoes"].sum()
    sub = df[df["area"] == area]
    if sub.empty or not total_geral:
        return {}

    adm_area = sub["total_admissoes"].sum()
    por_cbo = (
        sub.assign(massa=sub["salario_medio"] * sub["total_admissoes"])
        .groupby(["cbo_4", "ocupacao"], as_index=False)
        .agg(adm=("total_admissoes", "sum"), massa=("massa", "sum"))
    )
    por_cbo["salario"] = por_cbo["massa"] / por_cbo["adm"]
    mais_contrata = por_cbo.sort_values("adm", ascending=False).iloc[0]
    mais_paga = por_cbo.sort_values("salario", ascending=False).iloc[0]

    return {
        "salario_medio": round(float(por_cbo["massa"].sum() / adm_area), 2),
        "variacao_salarial_pct": _variacao_salarial(sub),
        "trimestres_comparados": _trimestres_completos(sub)[-2:],
        "participacao_pct": round(adm_area / total_geral * 100, 1),
        "n_ocupacoes": int(por_cbo.shape[0]),
        "mais_contrata_nome": mais_contrata["ocupacao"],
        "mais_contrata_pct": round(mais_contrata["adm"] / adm_area * 100, 1),
        "mais_paga_nome": mais_paga["ocupacao"],
        "mais_paga_salario": round(float(mais_paga["salario"]), 2),
    }


# ==============================================================================
# Inferência
# ==============================================================================
def _probabilidades_por_cbo(clf, perfil: Dict[str, Any], sexos: List[str], versao: str) -> np.ndarray:
    """
    Probabilidade de cada família CBO para o perfil.

    O classificador recebe ``area_cbo`` como entrada. Para cada ocupação, usamos a
    probabilidade calculada com a área *dessa ocupação* no formato em que o modelo foi
    treinado (ver src/cbo_areas.py). Assim os modelos atuais (mapeamento legado) e os
    futuros (mapeamento v2) funcionam com a mesma interface.
    """
    classes = [str(c).zfill(4) for c in clf.classes_]
    area_modelo = [area_por_versao(c, versao) for c in classes]
    areas_unicas = sorted(set(area_modelo))

    linhas = [
        {**perfil, "sexo_label": sx, "area_cbo": a}
        for a in areas_unicas
        for sx in sexos
    ]
    probs = clf.predict_proba(pd.DataFrame(linhas)).reshape(len(areas_unicas), len(sexos), len(classes)).mean(axis=1)
    idx_area = {a: i for i, a in enumerate(areas_unicas)}
    return np.array([probs[idx_area[area_modelo[j]], j] for j in range(len(classes))])


def prever_perfil(dados_usuario: Dict[str, Any]) -> Dict[str, Any]:
    """
    Inferência com os modelos RandomForest do RS, filtrando em cascata:
    1) Grande Área → 2) Subcategoria → 3) Nível hierárquico.
    Modo Neutro: calcula para os dois sexos e usa a média.
    """
    idade = int(dados_usuario.get("idade", 23))
    escolaridade = dados_usuario.get("escolaridade", "Superior Incompleto")
    municipio = dados_usuario.get("municipio", "Porto Alegre")
    area_interesse = dados_usuario.get("area_interesse", "Tecnologia e Dados")
    subcategoria_alvo = dados_usuario.get("subcategoria", TODAS_SUBCATEGORIAS)
    nivel_alvo = dados_usuario.get("nivel_hierarquico", TODOS_NIVEIS)
    sexo = dados_usuario.get("sexo", "Feminino")
    modo_neutro = bool(dados_usuario.get("modo_neutro", False))

    clf, reg, origem = carregar_modelos()
    _, _, mapa_cbo = carregar_dados_apoio()
    if clf is None or reg is None:
        return {"status": "sem_modelo", "top_ocupacoes": [], "aviso_filtro": "Modelos indisponíveis.",
                "trilha": trilha_padrao("—", escolaridade, municipio, area_interesse), "gemini_ativo": False,
                "origem_modelo": origem, "modo_neutro_aplicado": modo_neutro}

    versao = _versao_mapeamento(origem)
    sexos = ["Feminino", "Masculino"] if modo_neutro else [sexo]
    perfil = {"municipio": municipio, "idade": idade, "escolaridade": escolaridade}

    classes = np.array([str(c).zfill(4) for c in clf.classes_])
    probs = _probabilidades_por_cbo(clf, perfil, sexos, versao)
    areas_subs = [area_subcategoria_cbo(c) for c in classes]

    # Filtro 1: Grande Área (sempre)
    mascara = np.array([a == area_interesse for a, _ in areas_subs])
    aviso_filtro = None

    # Filtro 2: Subcategoria
    if subcategoria_alvo != TODAS_SUBCATEGORIAS:
        m_sub = mascara & np.array([s == subcategoria_alvo for _, s in areas_subs])
        if m_sub.any():
            mascara = m_sub
        else:
            aviso_filtro = f"Nenhuma ocupação do modelo em **{subcategoria_alvo}**. Mostrando toda a área."

    # Filtro 3: Nível hierárquico
    if nivel_alvo != TODOS_NIVEIS:
        m_niv = mascara & np.array([classificar_nivel_cbo(c) == nivel_alvo for c in classes])
        if m_niv.any():
            mascara = m_niv
        else:
            aviso_filtro = f"Nenhuma ocupação do modelo no nível **{nivel_alvo}** para esse filtro. Mostrando todos os níveis."

    if not mascara.any():
        mascara = np.ones(len(classes), dtype=bool)
        aviso_filtro = "A área escolhida não tem ocupações no modelo. Mostrando todas as ocupações."

    probs = np.where(mascara, probs, 0.0)
    if probs.sum() > 0:
        probs = probs / probs.sum()

    candidatos = [i for i in np.argsort(probs)[::-1] if mascara[i]][:5]

    ocupacoes = []
    for idx in candidatos:
        cbo_cod = classes[idx]
        linhas_reg = pd.DataFrame([
            {**perfil, "sexo_label": sx, "area_cbo": area_por_versao(cbo_cod, versao), "cbo_4": cbo_cod}
            for sx in sexos
        ])
        sal_est = float(reg.predict(linhas_reg).mean())
        nome = mapa_cbo.get(cbo_cod, f"Ocupação CBO {cbo_cod}")
        est = _estatisticas_cbo(cbo_cod)
        ocupacoes.append({
            "cbo_codigo": cbo_cod,
            "ocupacao": f"{nome} (CBO {cbo_cod})",
            "ocupacao_limpa": nome,
            "subcategoria": areas_subs[idx][1],
            "nivel_hierarquico": classificar_nivel_cbo(cbo_cod),
            "probabilidade": round(float(probs[idx]), 4),
            "salario_estimado": round(sal_est, 2),
            "salario_observado": est["salario_observado"],
            "tendencia_salario_pct": est["tendencia_salario_pct"],
            "participacao_area_pct": est["participacao_area_pct"],
        })

    top1 = ocupacoes[0]
    trilha, ia_ativa = gerar_trilha_habilidades(
        ocupacao_principal=top1["ocupacao_limpa"],
        escolaridade=escolaridade,
        municipio=municipio,
        area=area_interesse,
        nivel_hierarquico=top1["nivel_hierarquico"],
        subcategoria=top1["subcategoria"],
    )

    return {
        "status": "ok",
        "origem_modelo": origem,
        "modo_neutro_aplicado": modo_neutro,
        "aviso_filtro": aviso_filtro,
        "top_ocupacoes": ocupacoes,
        "trilha": trilha,
        "gemini_ativo": ia_ativa,
    }


# ==============================================================================
# Radar Reverso
# ==============================================================================
def buscar_demanda_reversa(area_cbo: str, granularidade: str = "Acumulado 12 Meses",
                           periodo: str = "Últimos 12 Meses") -> List[Dict[str, Any]]:
    """Filtra radar_agregado_rs.parquet por área, granularidade e período."""
    df_radar, _, _ = carregar_dados_apoio()
    if not df_radar.empty:
        filtro = df_radar[
            (df_radar["area_cbo"] == area_cbo)
            & (df_radar["granularidade"] == granularidade)
            & (df_radar["periodo"] == periodo)
        ].sort_values(by="indice_aquecimento", ascending=False)
        if not filtro.empty:
            return filtro.to_dict(orient="records")
    return []


def buscar_serie_historica_rs(area_cbo: str) -> List[Dict[str, Any]]:
    """Série trimestral do saldo e do salário médio de admissão (ponderado) para a área."""
    df_radar, _, _ = carregar_dados_apoio()
    if df_radar.empty:
        return []
    sub = df_radar[(df_radar["area_cbo"] == area_cbo) & (df_radar["granularidade"] == "Por Trimestre")].copy()
    if sub.empty:
        return []
    peso = sub["admissoes"] if "admissoes" in sub.columns else sub["saldo_liquido"].clip(lower=1)
    sub["massa"] = sub["salario_medio_admissao"] * peso
    sub["peso"] = peso
    hist = (
        sub.groupby("periodo", as_index=False)
        .agg(saldo_vagas=("saldo_liquido", "sum"), massa=("massa", "sum"), peso=("peso", "sum"))
        .sort_values("periodo")
    )
    hist["salario_medio_admissao"] = (hist["massa"] / hist["peso"]).round(2)
    hist["parcial"] = hist["periodo"].isin(TRIMESTRES_PARCIAIS)
    return hist[["periodo", "saldo_vagas", "salario_medio_admissao", "parcial"]].to_dict(orient="records")


def buscar_salario_escolaridade(area_cbo: str) -> List[Dict[str, Any]]:
    """
    Salário estimado pelo regressor para cada escolaridade, nas ocupações da área
    (perfil de referência: Porto Alegre, 23 anos, média dos dois sexos).
    Substitui o gráfico anterior, que aplicava multiplicadores fixos.
    """
    clf, reg, origem = carregar_modelos()
    if reg is None:
        return []
    versao = _versao_mapeamento(origem)
    df = _resumo_com_area()
    if df.empty:
        return []
    sub = df[df["area"] == area_cbo]
    if sub.empty:
        return []
    pesos = sub.groupby("cbo_4")["total_admissoes"].sum()
    escolaridades = ["Fundamental Completo", "Médio Completo", "Superior Incompleto", "Superior Completo", "Pós-Graduação"]
    linhas = [
        {"municipio": "Porto Alegre", "idade": 23, "sexo_label": sx, "escolaridade": esc,
         "area_cbo": area_por_versao(c, versao), "cbo_4": c}
        for esc in escolaridades for c in pesos.index for sx in ["Feminino", "Masculino"]
    ]
    df_in = pd.DataFrame(linhas)
    df_in["pred"] = reg.predict(df_in)
    df_in = df_in.groupby(["escolaridade", "cbo_4"], as_index=False)["pred"].mean()
    df_in["peso"] = df_in["cbo_4"].map(pesos)
    res = (
        df_in.assign(massa=df_in["pred"] * df_in["peso"])
        .groupby("escolaridade", as_index=False)
        .agg(massa=("massa", "sum"), peso=("peso", "sum"))
    )
    res["salario_estimado"] = (res["massa"] / res["peso"]).round(2)
    res["ordem"] = res["escolaridade"].map({e: i for i, e in enumerate(escolaridades)})
    return res.sort_values("ordem")[["escolaridade", "salario_estimado"]].to_dict(orient="records")


def buscar_distribuicao_hierarquica_rs(area_cbo: str) -> List[Dict[str, Any]]:
    """Participação nas admissões (amostra) e salário médio ponderado por nível hierárquico."""
    df = _resumo_com_area()
    if df.empty:
        return []
    sub = df[df["area"] == area_cbo].copy()
    if sub.empty:
        return []
    sub["nivel_hierarquico"] = sub["cbo_4"].apply(classificar_nivel_cbo)
    sub["massa_salarial"] = sub["salario_medio"] * sub["total_admissoes"]
    agg = (
        sub.groupby("nivel_hierarquico", as_index=False)
        .agg(total_admissoes=("total_admissoes", "sum"), massa_salarial=("massa_salarial", "sum"))
        .sort_values("total_admissoes", ascending=False)
    )
    agg["salario_medio"] = (agg["massa_salarial"] / agg["total_admissoes"]).round(2)
    agg["participacao_pct"] = (agg["total_admissoes"] / agg["total_admissoes"].sum() * 100).round(1)
    return agg[["nivel_hierarquico", "participacao_pct", "salario_medio"]].to_dict(orient="records")


# ==============================================================================
# IA generativa (Gemini) — plano de capacitação estruturado
# ==============================================================================
CONTEUDO_PADRAO_AREA = {
    "Tecnologia e Dados": {
        "competencias": ["Lógica de programação", "Modelagem de dados", "Versionamento com Git", "Resolução de problemas"],
        "ferramentas": ["Python", "SQL", "Power BI", "Git/GitHub", "Excel"],
    },
    "Administração e Negócios": {
        "competencias": ["Rotinas administrativas", "Atendimento ao cliente", "Organização e controle", "Comunicação escrita"],
        "ferramentas": ["Excel", "Pacote Office", "ERP", "E-mail corporativo"],
    },
    "Engenharia e Indústria": {
        "competencias": ["Normas de segurança (NRs)", "Leitura de desenho técnico", "Controle de qualidade", "Trabalho em equipe"],
        "ferramentas": ["EPIs", "Instrumentos de medição", "Excel", "Ferramentas manuais e elétricas"],
    },
    "Saúde e Ciências Biológicas": {
        "competencias": ["Biossegurança", "Acolhimento e humanização", "Registro de prontuário", "Trabalho em equipe multiprofissional"],
        "ferramentas": ["Prontuário eletrônico", "Protocolos assistenciais", "Pacote Office"],
    },
    "Logística e Transporte": {
        "competencias": ["Controle de estoque", "Roteirização", "Conferência de cargas", "Normas de segurança"],
        "ferramentas": ["WMS/ERP", "Coletor de dados", "Excel", "Aplicativos de rota"],
    },
    "Comércio e Serviços": {
        "competencias": ["Atendimento ao cliente", "Técnicas de venda", "Organização do ponto de venda", "Comunicação"],
        "ferramentas": ["Sistema de caixa/PDV", "Excel", "Redes sociais para vendas"],
    },
}

CURSOS_GRATUITOS_PADRAO = [
    "Programa Senac de Gratuidade (PSG) — Senac-RS",
    "Escola Virtual da Fundação Bradesco",
    "Escola Virtual de Governo (EV.G / Enap)",
]


def trilha_padrao(ocupacao: str, escolaridade: str, municipio: str, area: str) -> Dict[str, Any]:
    base = CONTEUDO_PADRAO_AREA.get(area, CONTEUDO_PADRAO_AREA["Comércio e Serviços"])
    return {
        "resumo": f"Caminho sugerido para {ocupacao} em {municipio}, a partir de {escolaridade.lower()}.",
        "competencias": base["competencias"],
        "ferramentas": base["ferramentas"],
        "cursos": CURSOS_GRATUITOS_PADRAO,
        "proximo_passo": "Monte um portfólio ou currículo com um projeto prático ligado a essa ocupação e "
                         "candidate-se a vagas de estágio ou entrada na sua região.",
    }


_SCHEMA_TRILHA = {
    "type": "OBJECT",
    "properties": {
        "resumo": {"type": "STRING"},
        "competencias": {"type": "ARRAY", "items": {"type": "STRING"}},
        "ferramentas": {"type": "ARRAY", "items": {"type": "STRING"}},
        "cursos": {"type": "ARRAY", "items": {"type": "STRING"}},
        "proximo_passo": {"type": "STRING"},
    },
    "required": ["resumo", "competencias", "ferramentas", "cursos", "proximo_passo"],
}


def _validar_trilha(dados: Any) -> Optional[Dict[str, Any]]:
    """Garante o formato esperado e limita tamanhos (o texto vem de um modelo externo)."""
    if not isinstance(dados, dict):
        return None
    def lista(chave, n):
        v = dados.get(chave)
        if not isinstance(v, list):
            return []
        return [str(x).strip()[:80] for x in v if str(x).strip()][:n]
    trilha = {
        "resumo": str(dados.get("resumo", "")).strip()[:240],
        "competencias": lista("competencias", 5),
        "ferramentas": lista("ferramentas", 6),
        "cursos": lista("cursos", 3),
        "proximo_passo": str(dados.get("proximo_passo", "")).strip()[:300],
    }
    if not trilha["competencias"] or not trilha["proximo_passo"]:
        return None
    return trilha


def _obter_chave_gemini() -> Optional[str]:
    chave = os.getenv("GEMINI_API_KEY")
    if not chave:
        try:
            chave = st.secrets["GEMINI_API_KEY"]
        except Exception:  # noqa: BLE001
            chave = None
    return chave.strip() if chave else None


@st.cache_data(ttl=3600, show_spinner=False)
def _listar_modelos_gemini(api_key: str) -> List[str]:
    """Modelos Gemini com generateContent disponíveis para a chave (chave vai no header)."""
    resp = requests.get(
        "https://generativelanguage.googleapis.com/v1beta/models",
        headers={"x-goog-api-key": api_key},
        timeout=10,
    )
    resp.raise_for_status()
    candidatos = []
    for m in resp.json().get("models", []):
        nome = m.get("name", "").replace("models/", "")
        if "generateContent" in m.get("supportedGenerationMethods", []) and "gemini" in nome.lower():
            if not any(x in nome.lower() for x in ["embedding", "image", "tts", "robotics", "computer-use", "live", "audio"]):
                candidatos.append(nome)
    candidatos.sort(key=lambda x: (0 if "flash" in x else 1, "lite" in x, x))
    return candidatos


@st.cache_data(ttl=3600, show_spinner=False)
def gerar_trilha_habilidades(
    ocupacao_principal: str,
    escolaridade: str,
    municipio: str,
    area: str,
    nivel_hierarquico: str = "",
    subcategoria: str = "",
) -> Tuple[Dict[str, Any], bool]:
    """
    Pede ao Gemini um plano de capacitação em JSON (resumo, competências, ferramentas,
    cursos, próximo passo). Se não houver chave ou a chamada falhar, devolve o plano padrão.
    Erros vão para o log do servidor e nunca para a tela (evita expor a chave).
    """
    api_key = _obter_chave_gemini()
    if not api_key:
        log.info("GEMINI_API_KEY não configurada; usando plano padrão.")
        return trilha_padrao(ocupacao_principal, escolaridade, municipio, area), False

    prompt = (
        "Você é um orientador de carreira para jovens universitários e recém-formados do Rio Grande do Sul "
        "(ODS 8, meta 8.6). Responda em português do Brasil, de forma objetiva.\n"
        f"Perfil: escolaridade '{escolaridade}', município '{municipio}'.\n"
        f"Ocupação-alvo (CBO): '{ocupacao_principal}' — área '{area}', subcategoria '{subcategoria}', "
        f"nível '{nivel_hierarquico}'.\n"
        "Devolva JSON com: resumo (1 frase motivadora e realista, até 25 palavras); "
        "competencias (4 itens curtos, até 4 palavras cada); ferramentas (4 a 6 nomes de ferramentas, "
        "softwares ou certificações); cursos (até 3 cursos gratuitos ou de baixo custo de instituições "
        "reconhecidas no Brasil, como Senac, Senai, Fundação Bradesco, Enap ou universidades públicas — "
        "não invente nomes de cursos, prefira citar a instituição e o tema); proximo_passo (1 ação concreta "
        "para fazer nesta semana, até 30 palavras)."
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": _SCHEMA_TRILHA,
            "temperature": 0.4,
        },
    }

    try:
        modelos = _listar_modelos_gemini(api_key)[:4]
    except Exception as e:  # noqa: BLE001
        log.warning("Falha ao listar modelos Gemini: %s", type(e).__name__)
        modelos = ["gemini-2.5-flash", "gemini-2.0-flash"]

    for modelo_id in modelos:
        try:
            resp = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{modelo_id}:generateContent",
                headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                json=payload,
                timeout=20,
            )
            if resp.status_code != 200:
                log.warning("Gemini %s: HTTP %s", modelo_id, resp.status_code)
                continue
            texto = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            trilha = _validar_trilha(json.loads(texto))
            if trilha:
                return trilha, True
            log.warning("Gemini %s: resposta fora do formato esperado", modelo_id)
        except Exception as e:  # noqa: BLE001
            log.warning("Gemini %s: %s", modelo_id, type(e).__name__)

    return trilha_padrao(ocupacao_principal, escolaridade, municipio, area), False


def escapar(texto: Any) -> str:
    """Escapa texto antes de inserir em HTML (conteúdo do Gemini é externo)."""
    return html.escape(str(texto), quote=True)
