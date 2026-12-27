"""Avalia os modelos em cada série, escolhe o melhor e prevê as próximas 4 semanas."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from src.modelos import MODELOS, avaliar, prever_adiante, walk_forward
from src.preparar_dados import RAIZ

SEMANAS_TESTE = 16
HORIZONTE = 4
NOMES = {
    "total": "Total de pedidos",
    "cama_mesa_banho": "Cama, mesa e banho",
    "beleza_saude": "Beleza e saúde",
    "esporte_lazer": "Esporte e lazer",
    "moveis_decoracao": "Móveis e decoração",
    "informatica_acessorios": "Informática e acessórios",
}
COR, COR_DESTAQUE, SECUNDARIO, GRADE, TEXTO = "#1f4e63", "#d9822b", "#6b7780", "#e3e7ea", "#1f272b"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRADE, "axes.labelcolor": SECUNDARIO,
    "xtick.color": SECUNDARIO, "ytick.color": SECUNDARIO, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 110,
})


def carregar() -> pd.DataFrame:
    return pd.read_csv(RAIZ / "dados" / "vendas_semanais.csv", parse_dates=["semana"]).set_index("semana")


def titulo(ax, principal: str, apoio: str) -> None:
    ax.set_title(principal, loc="left", fontsize=13, fontweight="bold", color=TEXTO, pad=24)
    ax.text(0, 1.02, apoio, transform=ax.transAxes, fontsize=9.5, color=SECUNDARIO)


def grafico_total(serie: pd.Series, previsoes: pd.DataFrame, melhor: str, futuro: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.4))
    recorte = serie.iloc[-(SEMANAS_TESTE + 20):]
    ax.plot(recorte.index, recorte.values, color=SECUNDARIO, linewidth=1.6, label="Pedidos reais")
    ax.plot(previsoes.index, previsoes[melhor], color=COR, linewidth=2, label=f"{melhor} (teste)")
    ax.plot(futuro.index, futuro["previsao"], color=COR_DESTAQUE, linewidth=2, marker="o", markersize=4,
            label="Previsão das próximas 4 semanas")
    ax.fill_between(futuro.index, futuro["minimo"], futuro["maximo"], color=COR_DESTAQUE, alpha=0.18,
                    linewidth=0, label="Faixa de 80%")
    ax.axvline(previsoes.index[0], color=GRADE, linewidth=1, linestyle="--")
    ax.text(previsoes.index[0], ax.get_ylim()[0], "  início do teste", fontsize=8.5, color=SECUNDARIO, va="bottom")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", ".")))
    meses = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda v, _: f"{meses[matplotlib.dates.num2date(v).month - 1]}/{str(matplotlib.dates.num2date(v).year)[2:]}"))
    ax.grid(axis="y", color=GRADE, linewidth=0.8)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    titulo(ax, "Pedidos por semana: real, teste e previsão", "cada ponto do teste foi previsto só com as semanas anteriores")
    fig.tight_layout()
    fig.savefig(RAIZ / "graficos" / "previsao_total.png")
    plt.close(fig)


def grafico_erros(tabela: pd.DataFrame) -> None:
    tabela = tabela.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    y = np.arange(len(tabela))
    ax.barh(y + 0.18, tabela["wape_ingenuo"], height=0.34, color=GRADE, label="Ingênuo (última semana)")
    ax.barh(y - 0.18, tabela["wape_melhor"], height=0.34, color=COR, label="Modelo escolhido")
    for i, (base, melhor) in enumerate(zip(tabela["wape_ingenuo"], tabela["wape_melhor"])):
        ax.text(melhor + 0.3, i - 0.18, f"{melhor:.1f}%".replace(".", ","), va="center", fontsize=8.5, color=TEXTO)
        ax.text(base + 0.3, i + 0.18, f"{base:.1f}%".replace(".", ","), va="center", fontsize=8.5, color=SECUNDARIO)
    ax.set_yticks(y, tabela["serie"])
    ax.set_xlim(0, tabela[["wape_ingenuo", "wape_melhor"]].to_numpy().max() * 1.45)
    ax.set_xlabel("Erro (WAPE, %) nas 16 semanas de teste")
    ax.grid(axis="x", color=GRADE, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    titulo(ax, "Erro de previsão por série", "menor é melhor · o modelo escolhido é o de menor erro no teste")
    fig.tight_layout()
    fig.savefig(RAIZ / "graficos" / "erros_por_serie.png")
    plt.close(fig)


def main() -> None:
    (RAIZ / "graficos").mkdir(exist_ok=True)
    (RAIZ / "resultados").mkdir(exist_ok=True)
    dados = carregar()
    linhas_avaliacao, linhas_previsao = [], []
    for coluna in dados.columns:
        serie = dados[coluna]
        previsoes = walk_forward(serie, SEMANAS_TESTE)
        ranking = avaliar(previsoes)
        melhor = ranking[0]
        ingenuo = next(a for a in ranking if a.modelo.startswith("Ingênuo"))
        erros = (previsoes["real"] - previsoes[melhor.modelo]).to_numpy()
        futuro = prever_adiante(serie, melhor.modelo, HORIZONTE, erros)
        for a in ranking:
            linhas_avaliacao.append({"serie": NOMES[coluna], "modelo": a.modelo, "mae": round(a.mae, 1),
                                     "wape_pct": round(a.wape, 1), "escolhido": a.modelo == melhor.modelo})
        for semana, linha in futuro.iterrows():
            linhas_previsao.append({"serie": NOMES[coluna], "semana": semana.date(), "modelo": melhor.modelo,
                                    "previsao": round(linha["previsao"]), "minimo": round(linha["minimo"]),
                                    "maximo": round(linha["maximo"])})
        if coluna == "total":
            grafico_total(serie, previsoes, melhor.modelo, futuro)
    avaliacao = pd.DataFrame(linhas_avaliacao)
    avaliacao.to_csv(RAIZ / "resultados" / "avaliacao.csv", index=False)
    pd.DataFrame(linhas_previsao).to_csv(RAIZ / "resultados" / "previsao_4_semanas.csv", index=False)

    resumo = []
    for serie, grupo in avaliacao.groupby("serie", sort=False):
        escolhido = grupo[grupo["escolhido"]].iloc[0]
        base = grupo[grupo["modelo"].str.startswith("Ingênuo")].iloc[0]
        resumo.append({"serie": serie, "modelo": escolhido["modelo"],
                       "wape_melhor": escolhido["wape_pct"], "wape_ingenuo": base["wape_pct"]})
    grafico_erros(pd.DataFrame(resumo))
    print(pd.DataFrame(resumo).to_string(index=False))


if __name__ == "__main__":
    main()
