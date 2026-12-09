"""
Mapeamento de famílias CBO 2002 (4 dígitos) para Grande Área, Subcategoria e Nível.

Há dois mapeamentos de área neste módulo:

* ``area_subcategoria_cbo`` (versão "v2", corrigida): usada pela interface, pelos
  filtros e pelo pipeline de dados a partir de dez/2026.
* ``area_cbo_legado`` (versão "legado"): cópia fiel da função ``mapear_grande_area_cbo``
  do notebook ``notebooks/Busca_CAGED.ipynb``, que gerou os modelos e as bases atuais.
  Os modelos recebem ``area_cbo`` como variável de entrada, então precisam receber a
  área exatamente como foi calculada no treino. Não altere esta função.
"""
from typing import Dict, List, Tuple

AREAS_SUBCATEGORIAS: Dict[str, List[str]] = {
    "Tecnologia e Dados": [
        "Desenvolvimento de Sistemas & Dados",
        "Infraestrutura, Redes & Suporte Técnico",
        "Gestão & Governança de TI",
    ],
    "Administração e Negócios": [
        "Contabilidade, Finanças & Economia",
        "Comercial, Marketing & Recursos Humanos",
        "Apoio Administrativo & Atendimento",
    ],
    "Engenharia e Indústria": [
        "Engenharia Civil, Mecânica & Produção",
        "Técnicos Industriais & Manutenção",
        "Operação Fabril, Metalurgia & Obras",
        "Agropecuária & Agroindústria",
    ],
    "Saúde e Ciências Biológicas": [
        "Medicina, Enfermagem Superior & Terapias",
        "Técnicos & Auxiliares de Enfermagem/Saúde",
        "Apoio Hospitalar & Cuidados",
    ],
    "Logística e Transporte": [
        "Gestão Logística & Despacho",
        "Transporte Rodoviário & Motoristas",
        "Armazenagem, Estoque & Movimentação",
    ],
    "Comércio e Serviços": [
        "Vendas & Operação de Lojas/Mercados",
        "Alimentação, Gastronomia & Hotelaria",
        "Segurança, Limpeza & Serviços Gerais",
        "Educação & Ensino",
    ],
}

TODAS_SUBCATEGORIAS = "Todas as subcategorias"
TODOS_NIVEIS = "Todos os níveis (Automático)"

NIVEIS_HIERARQUICOS = [
    TODOS_NIVEIS,
    "Operacional & Execução",
    "Técnico & Supervisão",
    "Analista & Nível Superior",
    "Especialista Sênior (TI & Engenharia)",
    "Gerência Comercial & Operações",
    "Diretoria & Gestão Executiva",
]

# Revisão manual das famílias CBO que aparecem nos modelos atuais (Top 40 do RS).
# Tem prioridade sobre as regras gerais da função abaixo.
CBO_REVISADO: Dict[str, Tuple[str, str]] = {
    "1423": ("Administração e Negócios", "Comercial, Marketing & Recursos Humanos"),
    "2124": ("Tecnologia e Dados", "Desenvolvimento de Sistemas & Dados"),
    "3222": ("Saúde e Ciências Biológicas", "Técnicos & Auxiliares de Enfermagem/Saúde"),
    "3311": ("Comércio e Serviços", "Educação & Ensino"),
    "3541": ("Administração e Negócios", "Comercial, Marketing & Recursos Humanos"),
    "4110": ("Administração e Negócios", "Apoio Administrativo & Atendimento"),
    "4131": ("Administração e Negócios", "Contabilidade, Finanças & Economia"),
    "4141": ("Logística e Transporte", "Armazenagem, Estoque & Movimentação"),
    "4211": ("Administração e Negócios", "Apoio Administrativo & Atendimento"),
    "4221": ("Administração e Negócios", "Apoio Administrativo & Atendimento"),
    "4223": ("Administração e Negócios", "Apoio Administrativo & Atendimento"),
    "5132": ("Comércio e Serviços", "Alimentação, Gastronomia & Hotelaria"),
    "5134": ("Comércio e Serviços", "Alimentação, Gastronomia & Hotelaria"),
    "5135": ("Comércio e Serviços", "Alimentação, Gastronomia & Hotelaria"),
    "5142": ("Comércio e Serviços", "Segurança, Limpeza & Serviços Gerais"),
    "5143": ("Comércio e Serviços", "Segurança, Limpeza & Serviços Gerais"),
    "5162": ("Saúde e Ciências Biológicas", "Apoio Hospitalar & Cuidados"),
    "5173": ("Comércio e Serviços", "Segurança, Limpeza & Serviços Gerais"),
    "5174": ("Comércio e Serviços", "Segurança, Limpeza & Serviços Gerais"),
    "5199": ("Comércio e Serviços", "Segurança, Limpeza & Serviços Gerais"),
    "5211": ("Comércio e Serviços", "Vendas & Operação de Lojas/Mercados"),
    "6210": ("Engenharia e Indústria", "Agropecuária & Agroindústria"),
    "6220": ("Engenharia e Indústria", "Agropecuária & Agroindústria"),
    "6225": ("Engenharia e Indústria", "Agropecuária & Agroindústria"),
    "7152": ("Engenharia e Indústria", "Operação Fabril, Metalurgia & Obras"),
    "7155": ("Engenharia e Indústria", "Operação Fabril, Metalurgia & Obras"),
    "7170": ("Engenharia e Indústria", "Operação Fabril, Metalurgia & Obras"),
    "7242": ("Engenharia e Indústria", "Operação Fabril, Metalurgia & Obras"),
    "7243": ("Engenharia e Indústria", "Operação Fabril, Metalurgia & Obras"),
    "7640": ("Engenharia e Indústria", "Operação Fabril, Metalurgia & Obras"),
    "7641": ("Engenharia e Indústria", "Operação Fabril, Metalurgia & Obras"),
    "7823": ("Logística e Transporte", "Transporte Rodoviário & Motoristas"),
    "7825": ("Logística e Transporte", "Transporte Rodoviário & Motoristas"),
    "7832": ("Logística e Transporte", "Armazenagem, Estoque & Movimentação"),
    "7841": ("Logística e Transporte", "Armazenagem, Estoque & Movimentação"),
    "7842": ("Engenharia e Indústria", "Operação Fabril, Metalurgia & Obras"),
    "8421": ("Engenharia e Indústria", "Agropecuária & Agroindústria"),
    "8483": ("Engenharia e Indústria", "Agropecuária & Agroindústria"),
    "8485": ("Engenharia e Indústria", "Agropecuária & Agroindústria"),
    "9144": ("Engenharia e Indústria", "Técnicos Industriais & Manutenção"),
}


def _cbo4(cbo) -> str:
    return str(cbo).strip()[:4].zfill(4)


def area_subcategoria_cbo(cbo) -> Tuple[str, str]:
    """Versão corrigida (v2): devolve (Grande Área, Subcategoria) de uma família CBO."""
    c = _cbo4(cbo)
    if c in CBO_REVISADO:
        return CBO_REVISADO[c]

    p1, p2, p3 = c[0], c[:2], c[:3]

    # Tecnologia e Dados
    if c == "1425":
        return "Tecnologia e Dados", "Gestão & Governança de TI"
    if p3 == "317" or c == "2123":
        return "Tecnologia e Dados", "Infraestrutura, Redes & Suporte Técnico"
    if p3 in {"211", "212"}:
        return "Tecnologia e Dados", "Desenvolvimento de Sistemas & Dados"

    # Logística e Transporte
    if c == "1416" or p3 in {"342", "391"}:
        return "Logística e Transporte", "Gestão Logística & Despacho"
    if p3 == "782":
        return "Logística e Transporte", "Transporte Rodoviário & Motoristas"
    if p3 in {"414", "783", "784"}:
        return "Logística e Transporte", "Armazenagem, Estoque & Movimentação"

    # Saúde e Ciências Biológicas
    if p2 == "22" or c == "2515":
        return "Saúde e Ciências Biológicas", "Medicina, Enfermagem Superior & Terapias"
    if p2 == "32":
        return "Saúde e Ciências Biológicas", "Técnicos & Auxiliares de Enfermagem/Saúde"
    if p3 == "515" or c == "5162":
        return "Saúde e Ciências Biológicas", "Apoio Hospitalar & Cuidados"

    # Educação
    if p2 in {"23", "33"}:
        return "Comércio e Serviços", "Educação & Ensino"

    # Administração e Negócios
    if p3 in {"252", "351"} or c in {"4131", "4132"}:
        return "Administração e Negócios", "Contabilidade, Finanças & Economia"
    if p2 in {"12", "13", "14"} or p3 in {"253", "354"} or c in {"2521", "2523", "2524"}:
        return "Administração e Negócios", "Comercial, Marketing & Recursos Humanos"
    if p2 in {"24", "25", "35", "41", "42"}:
        return "Administração e Negócios", "Apoio Administrativo & Atendimento"

    # Engenharia e Indústria
    if p3 in {"202", "213", "214"} or p2 == "20":
        return "Engenharia e Indústria", "Engenharia Civil, Mecânica & Produção"
    if p1 == "6" or p3 in {"841", "842", "848"}:
        return "Engenharia e Indústria", "Agropecuária & Agroindústria"
    if p2 in {"30", "31", "91", "95", "99"} or p1 == "3":
        return "Engenharia e Indústria", "Técnicos Industriais & Manutenção"
    if p1 in {"7", "8", "9"}:
        return "Engenharia e Indústria", "Operação Fabril, Metalurgia & Obras"

    # Comércio e Serviços
    if p3 in {"512", "513"}:
        return "Comércio e Serviços", "Alimentação, Gastronomia & Hotelaria"
    if p3 in {"514", "516", "517", "519"} or p1 == "0":
        return "Comércio e Serviços", "Segurança, Limpeza & Serviços Gerais"
    if p1 == "2":
        return "Administração e Negócios", "Apoio Administrativo & Atendimento"
    return "Comércio e Serviços", "Vendas & Operação de Lojas/Mercados"


def area_cbo_legado(cbo_str) -> str:
    """Cópia fiel de ``mapear_grande_area_cbo`` do notebook que treinou os modelos atuais."""
    if not isinstance(cbo_str, str):
        cbo_str = str(cbo_str)
    if len(cbo_str) < 2:
        return "Comércio e Serviços"
    prefixo2 = cbo_str[:2]
    prefixo1 = cbo_str[0]

    if prefixo2 in {"21", "31"} or cbo_str.startswith("1425"):
        return "Tecnologia e Dados"
    if prefixo1 in {"1", "2"} and prefixo2 in {"12", "13", "14", "25", "41"}:
        return "Administração e Negócios"
    if prefixo2 in {"41", "42"}:
        return "Administração e Negócios"
    if prefixo1 in {"3", "7", "8", "9"} and prefixo2 not in {"31", "32", "35"}:
        return "Engenharia e Indústria"
    if prefixo2 in {"22", "32"}:
        return "Saúde e Ciências Biológicas"
    if prefixo2 in {"78", "52"}:
        return "Logística e Transporte"
    return "Comércio e Serviços"


def area_por_versao(cbo, versao: str) -> str:
    """Área no formato que um modelo espera, conforme a versão do mapeamento usada no treino."""
    if versao == "legado":
        return area_cbo_legado(_cbo4(cbo))
    return area_subcategoria_cbo(cbo)[0]


def classificar_nivel_cbo(cbo) -> str:
    """Nível hierárquico a partir da estrutura da CBO 2002 (grande grupo e subgrupo)."""
    c = _cbo4(cbo)
    p1, p2, p3 = c[0], c[:2], c[:3]

    if p1 == "1":
        if p2 in {"11", "12"} or c in {"1311", "1312", "1313", "1421", "1422", "1425"}:
            return "Diretoria & Gestão Executiva"
        return "Gerência Comercial & Operações"
    if p1 == "2":
        if p3 in {"212", "213", "214", "201", "202"}:
            return "Especialista Sênior (TI & Engenharia)"
        return "Analista & Nível Superior"
    if p1 == "3":
        return "Técnico & Supervisão"
    return "Operacional & Execução"
