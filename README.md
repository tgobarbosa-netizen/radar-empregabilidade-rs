# Radar de Empregabilidade & Demanda Ocupacional (RS)

Aplicação web de apoio à decisão profissional, construída sobre dados agregados do **Novo CAGED** para o Rio Grande do Sul. Projeto Final da disciplina de Inteligência Artificial, alinhado à **ODS 8**.

**Aplicação publicada:** https://radar-empregabilidade-rs.streamlit.app

---

## Sumário

- [O problema](#o-problema)
- [Funcionalidades](#funcionalidades)
- [Como funciona](#como-funciona)
- [Dados](#dados)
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
|  **Modo Estudante** | A partir de município, idade, sexo, escolaridade e área, mostra até 5 ocupações (famílias CBO) mais prováveis, salário estimado e um plano de capacitação. |
|  **Radar Reverso** | Mapa e ranking de municípios por área, com visão de 12 meses, trimestral ou mensal, além de séries históricas. |
|  **Sobre o Projeto** | Justificativa, fontes e relação com a ODS 8. |

Recursos adicionais:

- **Filtros em cascata** por subcategoria e nível hierárquico da CBO.
- **Modo Neutro:** calcula a previsão para os dois sexos e usa a média, de modo que o sexo informado não altera o resultado.
- **IA generativa:** a API do Google Gemini escreve o plano de capacitação. Sem chave ou em caso de falha, o app exibe um texto padrão.

## Como funciona

```text
Perfil do usuário
      │
      ▼
Classificador (Random Forest) ──► probabilidade de cada família CBO
      │
      ▼
Filtros de subcategoria e nível ──► até 5 ocupações
      │
      ▼
Regressor (Random Forest) ──► salário estimado por ocupação
      │
      ▼
Gemini (ou texto padrão) ──► plano de capacitação
```

| Componente | Entradas | Saída |
| :--- | :--- | :--- |
| `RandomForestClassifier` | município, idade, sexo, escolaridade, área | probabilidade entre 40 famílias CBO |
| `RandomForestRegressor` | as mesmas + código CBO | salário estimado |

O Radar Reverso **não usa machine learning**: ele filtra e agrega dados já calculados.

Os modelos salvos em `models/` foram gerados com **scikit-learn 1.6.1**. Se não puderem ser carregados, o app treina modelos substitutos em memória com **dados simulados** a partir das bases agregadas. Os resultados desse modo são diferentes e servem apenas como contingência.

**Tecnologias:** Python, Streamlit, Plotly, pandas, NumPy, scikit-learn, joblib, PyArrow e API REST do Google Gemini.

## Dados

| Arquivo | Conteúdo |
| :--- | :--- |
| `data/radar_agregado_rs.parquet` | Indicadores por área, município e período (497 municípios, 6 áreas, 05/2025 a 04/2026). |
| `data/resumo_cbo_rs.parquet` | Salário médio e admissões por trimestre para 40 famílias CBO. |
| `data/cbo_dicionario.csv` | Nomes das famílias ocupacionais da CBO. |

**Fonte:** microdados do Novo CAGED (Ministério do Trabalho e Emprego) e Classificação Brasileira de Ocupações (CBO 2002).

## Estrutura do repositório

```text
radar-empregabilidade-rs/
├── app.py                  # Interface Streamlit
├── src/
│   └── inference.py        # Carga de dados, modelos, filtros e Gemini
├── data/                   # Bases agregadas e dicionário CBO
├── models/                 # Modelos serializados (.joblib)
├── docs/
│   └── PLANO_DE_TRABALHO.md
├── .devcontainer/          # Ambiente para GitHub Codespaces
└── requirements.txt
```

## Como executar

Pré-requisito: **Python 3.11 ou 3.12**.

```bash
git clone https://github.com/tgobarbosa-netizen/radar-empregabilidade-rs.git
cd radar-empregabilidade-rs

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/Mac

pip install -r requirements.txt
pip install scikit-learn==1.6.1   # versão usada para salvar os modelos

streamlit run app.py
```

### Chave do Gemini (opcional)

```bash
# Windows (PowerShell)
$env:GEMINI_API_KEY="sua_chave"

# Linux/Mac
export GEMINI_API_KEY="sua_chave"
```

No Streamlit Community Cloud, cadastre `GEMINI_API_KEY` em **Secrets**. Nunca envie a chave para o repositório.

## Privacidade

O app não pede nome, CPF ou e-mail e não grava o formulário em banco de dados. Quando o Gemini está ativo, são enviados à API: escolaridade, município, ocupação, subcategoria e nível hierárquico.

## Limitações conhecidas

- **As estimativas não são uma previsão de contratação.** A porcentagem é a saída do classificador e não representa a chance real de conseguir a vaga.
- **Salários estimados podem ficar muito acima da média observada** nas bases do próprio projeto. Use apenas como referência didática.
- **Cobertura de ocupações restrita a 40 famílias CBO.** Em Tecnologia e Dados há apenas uma (2124). Algumas subcategorias não têm nenhuma, e nesses casos o filtro é ignorado.
- **O gráfico de salário por escolaridade é uma simulação:** aplica multiplicadores fixos sobre a média da área.
- **Trimestres das pontas são parciais** (2025-T2 e 2026-T2), o que afeta a comparação entre períodos.
- **Indicadores de saldo precisam de validação:** não há valores negativos na base e os totais divergem entre as visões mensal, trimestral e anual.
- **Reprodutibilidade:** os scripts de ETL e de treinamento ainda não estão no repositório, e não há métricas de avaliação publicadas.
- **O Modo Neutro não elimina todo viés:** o modelo continua treinado com a variável sexo.
- **O plano gerado por IA não consulta dados de vagas** e pode conter imprecisões.

## Próximos passos

- [ ] Publicar o pipeline de ETL e o script de treinamento
- [ ] Avaliar os modelos (acurácia Top-5, F1 e erro médio salarial)
- [ ] Corrigir a calibração do salário estimado
- [ ] Revisar o cálculo do saldo e documentar o Índice de Aquecimento
- [ ] Ampliar a cobertura de famílias CBO
- [ ] Fixar as versões das dependências

## Equipe

| Integrante | Responsabilidade |
| :--- | :--- |
| _Thiago Barbosa_ | Engenharia de Dados e ETL |
| _Natã Cardoso_ | Modelagem Preditiva |
| _Guilherme_ | Backend e IA Generativa |
| _Guilherme Guimarães_ | Front-end e UX |
| _Nome_ | Negócio (ODS), QA e Documentação |

Cronograma e divisão de sprints em [`docs/PLANO_DE_TRABALHO.md`](docs/PLANO_DE_TRABALHO.md).
