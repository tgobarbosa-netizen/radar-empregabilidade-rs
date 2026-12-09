"""
ETL do Radar de Empregabilidade RS — Novo CAGED + IBGE via Google BigQuery (Base dos Dados).

Gera em ``data/``:
  * dataset_treino_rs.parquet  — amostra de admissões para treinar os modelos (não vai para o Git)
  * radar_agregado_rs.parquet  — indicadores por área × município × período (12m, trimestre, mês)
  * resumo_cbo_rs.parquet      — admissões e salário médio por família CBO × trimestre (Top 40)
  * cbo_dicionario.csv         — nomes oficiais das famílias CBO 2002

Versão revisada do notebook ``notebooks/Busca_CAGED.ipynb`` (que gerou os artefatos atuais).
Mudanças em relação ao notebook:
  * área da CBO pelo mapeamento corrigido (``--mapeamento v2``, padrão); ``legado`` reproduz o notebook;
  * o saldo negativo não é mais descartado e a base ganha a coluna ``admissoes``;
  * ``variacao_salarial_pct`` passa a ser a variação real em relação ao período anterior;
  * ``resumo_cbo_rs`` usa todas as admissões do RS (não só a amostra de treino).

Uso no Google Colab (a partir da raiz do repositório):
    from google.colab import auth; auth.authenticate_user()
    %run pipeline/etl_caged.py --billing-project SEU_PROJETO_GCP
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.cbo_areas import area_cbo_legado, area_subcategoria_cbo  # noqa: E402

N_CBOS_MODELO = 40
N_AMOSTRA_TREINO = 250_000

QUERY_CAGED = """
WITH ultimas_competencias AS (
    SELECT DISTINCT ano, mes
    FROM `basedosdados.br_me_caged.microdados_movimentacao`
    WHERE sigla_uf = 'RS'
    ORDER BY ano DESC, mes DESC
    LIMIT 12
)
SELECT
    m.ano, m.mes, m.id_municipio, m.cbo_2002, m.saldo_movimentacao,
    m.idade, m.sexo, m.grau_instrucao, m.salario_mensal
FROM `basedosdados.br_me_caged.microdados_movimentacao` AS m
INNER JOIN ultimas_competencias AS u ON m.ano = u.ano AND m.mes = u.mes
WHERE m.sigla_uf = 'RS'
  AND m.cbo_2002 IS NOT NULL
  AND m.id_municipio IS NOT NULL
"""

QUERY_MUNICIPIOS = """
SELECT id_municipio, nome AS municipio, ST_Y(centroide) AS lat, ST_X(centroide) AS lon
FROM `basedosdados.br_bd_diretorios_brasil.municipio`
WHERE sigla_uf = 'RS'
"""

QUERY_CBO = """
SELECT DISTINCT SUBSTR(cbo_2002, 1, 4) AS cbo_4, descricao_familia AS ocupacao_nome
FROM `basedosdados.br_bd_diretorios_brasil.cbo_2002`
WHERE cbo_2002 IS NOT NULL
"""

ESCOLARIDADE = {
    "1": "Fundamental Incompleto", "2": "Fundamental Incompleto", "3": "Fundamental Incompleto",
    "4": "Fundamental Incompleto", "5": "Fundamental Completo", "6": "Médio Incompleto",
    "7": "Médio Completo", "8": "Superior Incompleto", "9": "Superior Completo",
    "10": "Pós-Graduação", "11": "Pós-Graduação", "80": "Pós-Graduação",
}


def ler_bigquery(query: str, billing_project: str) -> pd.DataFrame:
    import basedosdados as bd  # importado aqui para os testes rodarem sem a biblioteca
    return bd.read_sql(query, billing_project_id=billing_project)


def limpar(df: pd.DataFrame, df_mun: pd.DataFrame, mapeamento: str) -> pd.DataFrame:
    df = df.copy()
    df["id_municipio"] = df["id_municipio"].astype(str)
    df_mun = df_mun.assign(id_municipio=df_mun["id_municipio"].astype(str))
    df = df.merge(df_mun, on="id_municipio", how="inner")

    df["saldo_movimentacao"] = pd.to_numeric(df["saldo_movimentacao"], errors="coerce").fillna(0).astype(int)
    df["salario_mensal"] = pd.to_numeric(df["salario_mensal"], errors="coerce")
    df.loc[(df["salario_mensal"] < 500) | (df["salario_mensal"] > 50000), "salario_mensal"] = np.nan
    df["idade"] = pd.to_numeric(df["idade"], errors="coerce").fillna(25).clip(16, 70).astype(int)

    df["cbo_2002"] = df["cbo_2002"].astype(str)
    df["cbo_4"] = df["cbo_2002"].str.slice(0, 4)
    if mapeamento == "legado":
        df["area_cbo"] = df["cbo_2002"].apply(area_cbo_legado)
    else:
        mapa = {c: area_subcategoria_cbo(c)[0] for c in df["cbo_4"].unique()}
        df["area_cbo"] = df["cbo_4"].map(mapa)
    df["escolaridade"] = df["grau_instrucao"].astype(str).str.strip().map(ESCOLARIDADE).fillna("Médio Completo")
    df["sexo_label"] = df["sexo"].astype(str).map({"1": "Masculino", "3": "Feminino"}).fillna("Outro")

    df["ano"] = df["ano"].astype(int)
    df["mes"] = df["mes"].astype(int)
    df["trimestre"] = df["ano"].astype(str) + "-T" + (((df["mes"] - 1) // 3) + 1).astype(str)
    df["mes_ano"] = df["ano"].astype(str) + "-" + df["mes"].astype(str).str.zfill(2)
    return df


def agregar_radar(df: pd.DataFrame) -> pd.DataFrame:
    """Indicadores por área × município em três recortes de tempo."""
    df = df.assign(admissao=(df["saldo_movimentacao"] == 1).astype(int))

    def recorte(col_periodo, granularidade):
        grupos = ["area_cbo", "municipio", "lat", "lon"] + ([col_periodo] if col_periodo else [])
        base = df.groupby(grupos, as_index=False).agg(
            saldo_liquido=("saldo_movimentacao", "sum"), admissoes=("admissao", "sum"))
        sal = (df[df["admissao"] == 1].groupby(grupos, as_index=False)["salario_mensal"].mean()
               .rename(columns={"salario_mensal": "salario_medio_admissao"}))
        res = base.merge(sal, on=grupos, how="left")
        res["granularidade"] = granularidade
        res["periodo"] = res[col_periodo] if col_periodo else "Últimos 12 Meses"
        if col_periodo:
            res = res.drop(columns=[col_periodo])
        return res

    radar = pd.concat([
        recorte(None, "Acumulado 12 Meses"),
        recorte("trimestre", "Por Trimestre"),
        recorte("mes_ano", "Mensal"),
    ], ignore_index=True)
    # Município sem admissão no período (só desligamentos) fica com a mediana salarial do recorte
    radar["salario_medio_admissao"] = radar["salario_medio_admissao"].fillna(
        radar.groupby(["area_cbo", "granularidade", "periodo"])["salario_medio_admissao"].transform("median"))

    # Variação salarial real em relação ao período anterior (mesma área e município)
    radar = radar.sort_values(["area_cbo", "municipio", "granularidade", "periodo"])
    anterior = radar.groupby(["area_cbo", "municipio", "granularidade"])["salario_medio_admissao"].shift(1)
    radar["variacao_salarial_pct"] = ((radar["salario_medio_admissao"] / anterior - 1) * 100).round(1)
    radar.loc[radar["granularidade"] == "Acumulado 12 Meses", "variacao_salarial_pct"] = np.nan

    chave = ["area_cbo", "granularidade", "periodo"]
    rank_saldo = radar.groupby(chave)["saldo_liquido"].rank(pct=True)
    rank_sal = radar.groupby(chave)["salario_medio_admissao"].rank(pct=True)
    radar["indice_aquecimento"] = ((0.65 * rank_saldo + 0.35 * rank_sal) * 100).round(1)

    return radar[["area_cbo", "municipio", "lat", "lon", "granularidade", "periodo", "saldo_liquido",
                  "admissoes", "salario_medio_admissao", "variacao_salarial_pct", "indice_aquecimento"]
                 ].reset_index(drop=True)


def resumo_cbo(admissoes: pd.DataFrame, n: int = N_CBOS_MODELO) -> pd.DataFrame:
    """Admissões e salário médio por família CBO × trimestre, para as N famílias mais frequentes."""
    adm = admissoes.dropna(subset=["salario_mensal"])
    top = adm["cbo_4"].value_counts().nlargest(n).index
    return (adm[adm["cbo_4"].isin(top)]
            .groupby(["cbo_4", "trimestre"], as_index=False)
            .agg(salario_medio=("salario_mensal", "mean"), total_admissoes=("salario_mensal", "count")))


def main(argv=None, leitor=ler_bigquery):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--billing-project", required=True, help="ID do projeto no Google Cloud (cobrança do BigQuery)")
    ap.add_argument("--saida", default="data")
    ap.add_argument("--mapeamento", choices=["v2", "legado"], default="v2")
    args = ap.parse_args(argv)
    os.makedirs(args.saida, exist_ok=True)

    print("1/5 - Microdados do Novo CAGED (RS, últimos 12 meses)...")
    df = leitor(QUERY_CAGED, args.billing_project)
    print(f"      {len(df):,} movimentações")

    print("2/5 - Coordenadas dos municípios (IBGE)...")
    df_mun = leitor(QUERY_MUNICIPIOS, args.billing_project)

    print(f"3/5 - Limpeza e features (mapeamento de áreas: {args.mapeamento})...")
    df = limpar(df, df_mun, args.mapeamento)
    admissoes = df[df["saldo_movimentacao"] == 1]

    treino = admissoes[["municipio", "idade", "sexo_label", "escolaridade", "area_cbo", "cbo_4",
                        "salario_mensal", "trimestre"]].dropna(subset=["salario_mensal", "cbo_4"])
    if len(treino) > N_AMOSTRA_TREINO:
        treino = treino.sample(n=N_AMOSTRA_TREINO, random_state=42)
    treino.to_parquet(os.path.join(args.saida, "dataset_treino_rs.parquet"), index=False)
    print(f"      dataset_treino_rs.parquet: {len(treino):,} linhas")

    print("4/5 - Radar Reverso e resumo por CBO...")
    radar = agregar_radar(df)
    radar.to_parquet(os.path.join(args.saida, "radar_agregado_rs.parquet"), index=False)
    resumo = resumo_cbo(admissoes)
    resumo.to_parquet(os.path.join(args.saida, "resumo_cbo_rs.parquet"), index=False)
    print(f"      radar_agregado_rs.parquet: {len(radar):,} linhas | resumo_cbo_rs.parquet: {len(resumo):,} linhas")

    print("5/5 - Dicionário CBO 2002...")
    dic = leitor(QUERY_CBO, args.billing_project).drop_duplicates(subset=["cbo_4"])
    dic.to_csv(os.path.join(args.saida, "cbo_dicionario.csv"), index=False)
    print(f"      cbo_dicionario.csv: {len(dic)} famílias")

    with open(os.path.join(args.saida, "etl_info.txt"), "w", encoding="utf-8") as f:
        f.write(f"mapeamento_area={args.mapeamento}\n")
        f.write(f"competencias={sorted(df['mes_ano'].unique())[0]}..{sorted(df['mes_ano'].unique())[-1]}\n")
    print("Pronto.")


if __name__ == "__main__":
    main()
