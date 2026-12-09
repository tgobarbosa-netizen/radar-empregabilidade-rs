"""
Treino e avaliação dos modelos do Radar de Empregabilidade RS.

Lê ``data/dataset_treino_rs.parquet`` e ``data/resumo_cbo_rs.parquet`` (gerados por etl_caged.py)
e grava em ``models/``:
  * classificador_cbo_rs.joblib — RandomForestClassifier (afinidade com as 40 famílias CBO)
  * regressor_salario_rs.joblib — RandomForestRegressor (salário de entrada)
  * metadata.json               — versão do mapeamento de áreas, versão do scikit-learn e métricas

Validação temporal: treina nos trimestres anteriores e testa no último trimestre da base.

Uso (Colab ou local), a partir da raiz do repositório:
    %run pipeline/treino_modelos.py
"""
import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURES = ["municipio", "idade", "sexo_label", "escolaridade", "area_cbo"]
PARAMS_RF = dict(n_estimators=80, max_depth=14, min_samples_leaf=10, random_state=42, n_jobs=-1)


def preprocessador(cols_cat):
    return ColumnTransformer([
        ("num", StandardScaler(), ["idade"]),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cols_cat),
    ])


def ler_mapeamento(pasta_dados: str) -> str:
    info = os.path.join(pasta_dados, "etl_info.txt")
    if os.path.exists(info):
        for linha in open(info, encoding="utf-8"):
            if linha.startswith("mapeamento_area="):
                return linha.strip().split("=", 1)[1]
    return "legado"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dados", default="data")
    ap.add_argument("--modelos", default="models")
    args = ap.parse_args(argv)
    os.makedirs(args.modelos, exist_ok=True)

    treino_total = pd.read_parquet(os.path.join(args.dados, "dataset_treino_rs.parquet"))
    resumo = pd.read_parquet(os.path.join(args.dados, "resumo_cbo_rs.parquet"))
    cbos = sorted(resumo["cbo_4"].astype(str).unique())  # mesmas 40 famílias do resumo/KPIs
    df = treino_total[treino_total["cbo_4"].astype(str).isin(cbos)].copy()
    print(f"Base: {len(df):,} admissões em {len(cbos)} famílias CBO")

    trimestres = sorted(df["trimestre"].unique())
    teste_tri = trimestres[-1]
    tr, te = df[df["trimestre"] != teste_tri], df[df["trimestre"] == teste_tri]
    print(f"Treino: {trimestres[:-1]} | Teste: [{teste_tri}]")

    # Classificador
    clf = Pipeline([("prep", preprocessador(FEATURES[:1] + FEATURES[2:])),
                    ("model", RandomForestClassifier(**PARAMS_RF))])
    clf.fit(tr[FEATURES], tr["cbo_4"])
    proba = clf.predict_proba(te[FEATURES])
    top5 = clf.classes_[np.argsort(proba, axis=1)[:, -5:]]
    pred = clf.classes_[proba.argmax(axis=1)]
    m_clf = {
        "acuracia_top1": round(float(accuracy_score(te["cbo_4"], pred)), 3),
        "acuracia_top5": round(float(np.mean([y in p for y, p in zip(te["cbo_4"], top5)])), 3),
        "f1_ponderado": round(float(f1_score(te["cbo_4"], pred, average="weighted")), 3),
    }
    print("Classificador:", m_clf)

    # Regressor
    feats_reg = FEATURES + ["cbo_4"]
    reg = Pipeline([("prep", preprocessador(FEATURES[:1] + FEATURES[2:] + ["cbo_4"])),
                    ("model", RandomForestRegressor(**PARAMS_RF))])
    reg.fit(tr[feats_reg], tr["salario_mensal"])
    pred_sal = reg.predict(te[feats_reg])
    m_reg = {
        "mae": round(float(mean_absolute_error(te["salario_mensal"], pred_sal)), 2),
        "r2": round(float(r2_score(te["salario_mensal"], pred_sal)), 3),
    }
    print("Regressor:", m_reg)

    joblib.dump(clf, os.path.join(args.modelos, "classificador_cbo_rs.joblib"), compress=3)
    joblib.dump(reg, os.path.join(args.modelos, "regressor_salario_rs.joblib"), compress=3)
    meta = {
        "mapeamento_area": ler_mapeamento(args.dados),
        "sklearn_versao": sklearn.__version__,
        "divisao_temporal": {"treino": trimestres[:-1], "teste": [teste_tri]},
        "n_classes": len(clf.classes_),
        "metricas_classificador": m_clf,
        "metricas_regressor": m_reg,
    }
    with open(os.path.join(args.modelos, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("Modelos e metadata.json gravados em", args.modelos)


if __name__ == "__main__":
    main()
