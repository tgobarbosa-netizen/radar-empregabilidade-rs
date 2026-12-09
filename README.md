# Radar de Empregabilidade & Demanda Ocupacional (RS)

Aplicação web de apoio à decisão profissional para jovens universitários, construída sobre microdados do **Novo CAGED** para o Rio Grande do Sul. Projeto Final da disciplina de Inteligência Artificial, alinhado à **ODS 8**.

**Aplicação publicada:** https://radar-empregabilidade-rs.streamlit.app

---

## Sumário

- [O problema](#o-problema)
- [Funcionalidades](#funcionalidades)
- [Como funciona](#como-funciona)
- [Desempenho dos modelos](#desempenho-dos-modelos)
- [Dados e pipeline](#dados-e-pipeline)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Como executar](#como-executar)
- [Limitações conhecidas](#limitações-conhecidas)
- [Próximos passos](#próximos-passos)
- [Equipe](#equipe)

## O problema

Estudantes e jovens em busca de trabalho costumam não saber quais ocupações contratam pessoas com o seu perfil, quanto se paga na entrada e em quais municípios há mais movimento. O projeto se relaciona à **ODS 8 (Trabalho Decente e Crescimento Econômico)**, **meta 8.6**: reduzir a proporção de jovens sem emprego, educação ou formação.

## Funcionalidades

| Aba | O que faz |
| :--- | :--- |
| **Modo Estudante** | Cards de KPI da área escolhida (salário médio de entrada e variação, fatia das contratações, ocupação que mais contrata e a mais bem paga). A partir de município, idade, sexo, escolaridade e área, mostra até 5 ocupações (famílias CBO) com maior afinidade, salário estimado e um plano de capacitação em cards. |
| **Radar Reverso** | Mapa e ranking de municípios por área, com visão de 12 meses, trimestral ou mensal, séries históricas, salário estimado por escolaridade e distribuição por nível hierárquico. |
| **Sobre o Projeto** | Justificativa, fontes, relação com a ODS 8 e métricas dos modelos. |

Recursos adicionais:

- **Filtros em cascata** por área, subcategoria e nível hierárquico da CBO. Só aparecem opções que têm ocupações no modelo.
- **Modo Neutro:** calcula a previsão para os dois sexos e usa a média, de modo que o sexo informado não altera o resultado.
- **IA generativa:** a API do Google Gemini devolve o plano de capacitação em JSON (competências, ferramentas, onde aprender e próximo passo), exibido em cards. Sem chave ou em caso de falha, o app mostra um plano padrão por área no mesmo formato.

## Como funciona

```text
Perfil do usuário
      │
      ▼
Classificador (Random Forest) ──► afinidade com cada família CBO
      │
      ▼
Filtros de área, subcategoria e nível ──► até 5 ocupações
      │
      ▼
Regressor (Random Forest) ──► salário estimado por ocupação
      │
      ▼
Gemini (ou plano padrão) ──► plano de capacitação em cards
```

| Componente | Entradas | Saída |
| :--- | :--- | :--- |
| `RandomForestClassifier` | município, idade, sexo, escolaridade, área | probabilidade entre 40 famílias CBO |
| `RandomForestRegressor` | as mesmas + código CBO | salário estimado |

O Radar Reverso **não usa machine learning**: ele filtra e agrega dados já calculados.

**Mapeamento de áreas.** A classificação de cada CBO em Grande Área fica em `src/cbo_areas.py`. Dados e modelos atuais usam a versão corrigida (`v2`). A regra do notebook original (`legado`) continua no módulo para reprodutibilidade, e o app entrega a área no formato que cada modelo espera, conforme `models/metadata.json`.

**Tecnologias:** Python, Streamlit, Plotly, pandas, NumPy, scikit-learn, joblib, PyArrow, Google BigQuery (Base dos Dados) e API REST do Google Gemini.

## Desempenho dos modelos

Validação temporal: treino em 2025-T2 a 2026-T1 e teste em 2026-T2 (dados de 05/2025 a 04/2026).

| Modelo | Métrica | Valor |
| :--- | :--- | :--- |
| Classificador | Acurácia Top-1 | 46,3% |
| Classificador | Acurácia Top-5 | 88,4% |
| Classificador | F1 ponderado | 0,348 |
| Regressor | MAE | R$ 300,77 |
| Regressor | R² | 0,392 |

Métricas da execução de `pipeline/treino_modelos.py` em 09/12/2026, com o mapeamento de áreas corrigido (v2), também gravadas em `models/metadata.json`. O teste usa a área real da ocupação como entrada, como acontece no app quando o usuário escolhe a área. Como o app mostra 5 ocupações, a Top-5 é a métrica mais próxima do uso real.

Na primeira versão (notebook original, mapeamento legado) os valores eram: Top-1 50,2%, Top-5 83,8%, F1 0,421, MAE R$ 297,54 e R² 0,394. A Top-1 caiu porque as áreas corrigidas agrupam ocupações mais parecidas entre si (Engenharia e Indústria, por exemplo, passou a ter 15), o que torna o primeiro lugar mais disputado; a Top-5 subiu.

## Dados e pipeline

| Arquivo | Conteúdo |
| :--- | :--- |
| `data/radar_agregado_rs.parquet` | Indicadores por área, município e período (497 municípios, 6 áreas, 05/2025 a 04/2026). |
| `data/resumo_cbo_rs.parquet` | Salário médio e total de admissões por trimestre para as 40 famílias CBO mais frequentes do RS (as mesmas do modelo). |
| `data/cbo_dicionario.csv` | Nomes das famílias ocupacionais da CBO 2002. |
| `models/metadata.json` | Mapeamento de áreas usado no treino, versão do scikit-learn e métricas. |

**Fontes:** microdados do Novo CAGED (Ministério do Trabalho e Emprego) e diretório de municípios do IBGE, consultados no **Google BigQuery** pelo projeto **Base dos Dados**; Classificação Brasileira de Ocupações (CBO 2002).

### Reproduzir os dados e os modelos

- `notebooks/Busca_CAGED.ipynb` — notebook original (Colab) da primeira versão, com as saídas da execução.
- `pipeline/etl_caged.py` — ETL revisado que gerou os arquivos atuais: consulta o BigQuery e gera os `.parquet` e o dicionário CBO.
- `pipeline/treino_modelos.py` — treina, avalia e grava os modelos e o `metadata.json`.

No Google Colab, a partir da raiz do repositório:

```python
!git clone https://github.com/tgobarbosa-netizen/radar-empregabilidade-rs.git
%cd radar-empregabilidade-rs
!pip install -q basedosdados scikit-learn==1.7.2

from google.colab import auth
auth.authenticate_user()

%run pipeline/etl_caged.py --billing-project SEU_PROJETO_GCP
%run pipeline/treino_modelos.py
```

Depois, suba para o repositório os arquivos atualizados de `data/` (exceto `dataset_treino_rs.parquet`) e `models/`. O app lê o `metadata.json` e passa a usar o mapeamento corrigido automaticamente. A consulta ao BigQuery usa a cota gratuita do projeto informado em `--billing-project`.

## Estrutura do repositório

```text
radar-empregabilidade-rs/
├── app.py                  # Interface Streamlit
├── src/
│   ├── inference.py        # Carga de dados, modelos, filtros, KPIs e Gemini
│   └── cbo_areas.py        # Mapeamento CBO → área, subcategoria e nível
├── pipeline/
│   ├── etl_caged.py        # ETL: BigQuery (Novo CAGED + IBGE) → data/
│   └── treino_modelos.py   # Treino e avaliação → models/
├── notebooks/
│   └── Busca_CAGED.ipynb   # Notebook original de ETL e treino (Colab)
├── data/                   # Bases agregadas e dicionário CBO
├── models/                 # Modelos (.joblib) e metadata.json
├── docs/
│   └── PLANO_DE_TRABALHO.md
├── .devcontainer/          # Ambiente para GitHub Codespaces
└── requirements.txt
```

## Como executar

Pré-requisito: **Python 3.11 a 3.14**.

```bash
git clone https://github.com/tgobarbosa-netizen/radar-empregabilidade-rs.git
cd radar-empregabilidade-rs

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/Mac

pip install -r requirements.txt
streamlit run app.py
```

Os modelos em `models/` estão salvos com **scikit-learn 1.7.2**, a versão fixada no `requirements.txt`. Se eles não puderem ser carregados, o app avisa na tela e usa modelos de contingência treinados com dados simulados.

### Chave do Gemini (opcional)

```bash
# Windows (PowerShell)
$env:GEMINI_API_KEY="sua_chave"

# Linux/Mac
export GEMINI_API_KEY="sua_chave"
```

No Streamlit Community Cloud, cadastre `GEMINI_API_KEY` em **Secrets**. Nunca envie a chave para o repositório. O app envia a chave no cabeçalho da requisição e não mostra erros da API na tela.

## Privacidade

O app não pede nome, CPF ou e-mail e não grava o formulário em banco de dados. Quando o Gemini está ativo, são enviados à API: escolaridade, município, ocupação, área, subcategoria e nível hierárquico.

## Limitações conhecidas

- **A afinidade não é previsão de contratação.** É a saída do classificador, normalizada entre as ocupações da área escolhida.
- **Cobertura de 40 famílias CBO.** Em Tecnologia e Dados há apenas uma (2124). Por isso a interface só mostra as subcategorias e os níveis com ocupações cobertas.
- **Mapeamento de áreas por regras da CBO:** as 40 famílias do modelo foram revisadas uma a uma; as demais seguem regras por grupo da CBO 2002 e podem ter classificações discutíveis.
- **Amostra de treino:** os modelos usam uma amostra de 250 mil admissões (das cerca de 3,1 milhões de movimentações do período). Os KPIs e o Radar Reverso usam a base completa.
- **Trimestres das pontas são parciais** (2025-T2 e 2026-T2). Os KPIs comparam só trimestres completos.
- **O Modo Neutro não elimina todo viés:** o modelo continua treinado com a variável sexo.
- **O plano gerado por IA não consulta dados de vagas** e pode conter imprecisões.

## Próximos passos

- [x] Publicar o pipeline de ETL e o script de treinamento
- [x] Avaliar os modelos (acurácia Top-5, F1 e erro médio salarial)
- [x] Corrigir a calibração do salário estimado
- [x] Fixar as versões das dependências
- [x] Rodar o pipeline revisado (mapeamento v2 e saldo com negativos) e atualizar `data/` e `models/`
- [ ] Ampliar a cobertura de famílias CBO

## Equipe

| Integrante | Responsabilidade |
| :--- | :--- |
| _Thiago Barbosa_ | Engenharia de Dados e ETL |
| _Natã Cardoso_ | Modelagem Preditiva |
| _Guilherme_ | Backend e IA Generativa |
| _Guilherme Guimarães_ | Front-end e UX |
| _Pedro Cardoso_ | Negócio (ODS), QA e Documentação |

Cronograma e divisão de sprints em [`docs/PLANO_DE_TRABALHO.md`](docs/PLANO_DE_TRABALHO.md).
