import os
from typing import Dict, List, Any
import joblib
import numpy as np
import pandas as pd
import streamlit as st


@st.cache_resource
def carregar_modelos():
    """Carrega os modelos serializados (.joblib) uma única vez em memória."""
    clf_path = os.path.join("models", "classificador_cbo_rs.joblib")
    reg_path = os.path.join("models", "regressor_salario_rs.joblib")
    if os.path.exists(clf_path) and os.path.exists(reg_path):
        return joblib.load(clf_path), joblib.load(reg_path)
    return None, None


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
    Executa a inferência real usando os modelos RandomForest (.joblib) do RS.
    Quando modo_neutro=True, calcula a média das probabilidades e salários entre os sexos
    para mitigar viés histórico de gênero.
    """
    idade = int(dados_usuario.get("idade", 23))
    escolaridade = dados_usuario.get("escolaridade", "Superior Incompleto")
    municipio = dados_usuario.get("municipio", "Porto Alegre")
    area_interesse = dados_usuario.get("area_interesse", "Tecnologia e Dados")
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
            probs = clf.predict_proba(df_in).mean(axis=0)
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
            probs = clf.predict_proba(df_in)[0]

        classes = clf.classes_
        top5_idx = np.argsort(probs)[::-1][:5]

        ocupacoes_reais = []
        for idx in top5_idx:
            cbo_cod = str(classes[idx]).zfill(4)
            prob_val = float(probs[idx])
            nome_cbo = mapa_cbo.get(cbo_cod, f"Ocupação CBO {cbo_cod}")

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

            tendencia_pct, total_vagas = _calcular_estatisticas_cbo(cbo_cod, df_resumo)

            ocupacoes_reais.append({
                "cbo_codigo": cbo_cod,
                "ocupacao": f"{nome_cbo} (CBO {cbo_cod})",
                "ocupacao_limpa": nome_cbo,
                "probabilidade": round(prob_val, 4),
                "salario_estimado": round(sal_est, 2),
                "tendencia_salario_pct": tendencia_pct,
                "saldo_vagas_12m": total_vagas,
            })

        recomendacao_llm = gerar_trilha_habilidades(
            ocupacao_principal=ocupacoes_reais[0]["ocupacao_limpa"],
            escolaridade=escolaridade,
            municipio=municipio,
        )

        return {
            "status": "modelos_reais_rs",
            "modo_neutro_aplicado": modo_neutro,
            "top_ocupacoes": ocupacoes_reais,
            "trilha_recomendada": recomendacao_llm,
        }

    # Contingência caso os arquivos .joblib não estejam presentes
    return {
        "status": "fallback",
        "modo_neutro_aplicado": modo_neutro,
        "top_ocupacoes": [
            {
                "cbo_codigo": "2124",
                "ocupacao": "Analistas de tecnologia da informação (CBO 2124)",
                "ocupacao_limpa": "Analistas de tecnologia da informação",
                "probabilidade": 0.45,
                "salario_estimado": 3200.00,
                "tendencia_salario_pct": 5.4,
                "saldo_vagas_12m": 1200,
            }
        ],
        "trilha_recomendada": gerar_trilha_habilidades("Analista de Dados", escolaridade, municipio),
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


def gerar_trilha_habilidades(ocupacao_principal: str, escolaridade: str, municipio: str) -> str:
    """
    Conecta com a API do Gemini (se configurada em Secrets/.env) ou aciona o fallback local.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        try:
            api_key = st.secrets.get("GEMINI_API_KEY")
        except Exception:
            api_key = None

    if api_key:
        try:
            from google import genai
            client = genai.Client(api_key=api_key)
            prompt = (
                f"Atue como um orientador de carreira focado no mercado do Rio Grande do Sul (ODS 8). "
                f"Para um candidato com escolaridade '{escolaridade}' em '{municipio}' mirando a ocupação "
                f"'{ocupacao_principal}', liste em 3 tópicos curtos: 1) Competências técnicas essenciais, "
                f"2) Ferramentas mais pedidas na região e 3) Um passo prático imediato."
            )
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
            )
            return response.text
        except Exception:
            pass

    return (
        f"**Plano de Ação Sugerido para {ocupacao_principal} ({municipio}):**\n"
        "- **Competências Técnicas:** Domínio dos fundamentos operacionais/analíticos exigidos pela CBO e leitura de indicadores.\n"
        "- **Ferramentas em Alta no RS:** Pacote Office/Excel Avançado, SQL/BI e ferramentas digitais colaborativas.\n"
        "- **Próximo Passo Prático:** Estruturar um portfólio prático aplicado a problemas reais da região metropolitana ou do interior gaúcho."
    )
