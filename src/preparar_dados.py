"""Gera dados/vendas_semanais.csv a partir dos CSVs brutos da Olist (opcional: o arquivo já está no repositório)."""

import sys
from pathlib import Path

import duckdb

RAIZ = Path(__file__).resolve().parent.parent
SAIDA = RAIZ / "dados" / "vendas_semanais.csv"
CATEGORIAS = {
    "cama_mesa_banho": "cama_mesa_banho",
    "beleza_saude": "beleza_saude",
    "esporte_lazer": "esporte_lazer",
    "moveis_decoracao": "moveis_decoracao",
    "informatica_acessorios": "informatica_acessorios",
}
# Semanas completas: a base começa a ter volume em jan/2017 e a coleta termina no fim de ago/2018.
INICIO, FIM = "2017-01-02", "2018-08-19"


def main(pasta_brutos: str) -> None:
    con = duckdb.connect()
    pasta = Path(pasta_brutos)
    for tabela in ["orders", "order_items", "products"]:
        caminho = (pasta / f"olist_{tabela}_dataset.csv").as_posix()
        con.execute(f"CREATE VIEW {tabela} AS SELECT * FROM read_csv_auto('{caminho}', header = true)")
    colunas = ",\n".join(
        f"count(DISTINCT CASE WHEN p.product_category_name = '{cat}' THEN o.order_id END) AS {nome}"
        for nome, cat in CATEGORIAS.items()
    )
    con.execute(f"""
        COPY (
            SELECT CAST(date_trunc('week', o.order_purchase_timestamp) AS DATE) AS semana,
                   count(DISTINCT o.order_id) AS total,
                   {colunas}
            FROM orders o
            LEFT JOIN order_items i USING (order_id)
            LEFT JOIN products p USING (product_id)
            WHERE o.order_status NOT IN ('canceled', 'unavailable')
              AND o.order_purchase_timestamp >= TIMESTAMP '{INICIO}'
              AND o.order_purchase_timestamp <  TIMESTAMP '{FIM}' + INTERVAL 1 DAY
            GROUP BY semana
            ORDER BY semana
        ) TO '{SAIDA.as_posix()}' (HEADER, DELIMITER ',')
    """)
    print(f"Arquivo gerado: {SAIDA}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(RAIZ / "dados" / "brutos"))
