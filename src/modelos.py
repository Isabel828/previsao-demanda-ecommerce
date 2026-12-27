"""Modelos de previsão semanal e avaliação com origem móvel (walk-forward)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

DEFASAGENS = (1, 2)
# Semana da Black Friday na base (segunda-feira da semana de 24/11/2017). Datas promocionais são conhecidas
# com antecedência, então podem entrar como variável no modelo.
SEMANAS_PROMOCIONAIS = {pd.Timestamp("2017-11-20")}


def ingenuo(historico: pd.Series) -> float:
    """Repete a última semana."""
    return float(historico.iloc[-1])


def media_movel(historico: pd.Series, janela: int = 4) -> float:
    """Média das últimas semanas."""
    return float(historico.iloc[-janela:].mean())


def montar_variaveis(serie: pd.Series) -> pd.DataFrame:
    """Valores das duas semanas anteriores e marcadores da semana promocional e da semana seguinte.

    Sazonalidade anual e mais defasagens foram testadas e pioraram o erro: com 85 semanas, a série tem
    menos de dois anos e o modelo não consegue aprender o ciclo anual.
    """
    df = pd.DataFrame({"y": serie})
    for d in DEFASAGENS:
        df[f"lag_{d}"] = serie.shift(d)
    df["promocao"] = [1.0 if s in SEMANAS_PROMOCIONAIS else 0.0 for s in serie.index]
    df["pos_promocao"] = [1.0 if (s - pd.Timedelta(weeks=1)) in SEMANAS_PROMOCIONAIS else 0.0 for s in serie.index]
    return df


def regressao(historico: pd.Series, proxima_semana: pd.Timestamp, alpha: float = 1.0) -> float:
    """Regressão Ridge treinada só com o histórico disponível até a semana anterior."""
    estendida = pd.concat([historico, pd.Series([np.nan], index=[proxima_semana])])
    variaveis = montar_variaveis(estendida)
    treino = variaveis.iloc[:-1].dropna()
    x_colunas = [c for c in variaveis.columns if c != "y"]
    modelo = Ridge(alpha=alpha).fit(treino[x_colunas], treino["y"])
    previsto = modelo.predict(variaveis.iloc[[-1]][x_colunas])[0]
    return float(max(previsto, 0.0))


MODELOS = {
    "Ingênuo (última semana)": lambda h, s: ingenuo(h),
    "Média móvel de 4 semanas": lambda h, s: media_movel(h),
    "Regressão com defasagens": regressao,
}


@dataclass
class Avaliacao:
    modelo: str
    mae: float
    wape: float


def wape(real: np.ndarray, previsto: np.ndarray) -> float:
    """Erro absoluto total sobre o volume total, em %. Funciona mesmo com semanas de valor baixo."""
    return float(100 * np.abs(real - previsto).sum() / np.abs(real).sum())


def walk_forward(serie: pd.Series, semanas_teste: int) -> pd.DataFrame:
    """Para cada semana de teste, cada modelo prevê usando só as semanas anteriores."""
    linhas = []
    for posicao in range(len(serie) - semanas_teste, len(serie)):
        historico, semana = serie.iloc[:posicao], serie.index[posicao]
        linha = {"semana": semana, "real": float(serie.iloc[posicao])}
        for nome, prever in MODELOS.items():
            linha[nome] = prever(historico, semana)
        linhas.append(linha)
    return pd.DataFrame(linhas).set_index("semana")


def avaliar(previsoes: pd.DataFrame) -> list[Avaliacao]:
    real = previsoes["real"].to_numpy()
    resultado = []
    for nome in MODELOS:
        previsto = previsoes[nome].to_numpy()
        resultado.append(Avaliacao(nome, float(np.abs(real - previsto).mean()), wape(real, previsto)))
    return sorted(resultado, key=lambda a: a.wape)


def prever_adiante(serie: pd.Series, modelo: str, semanas: int, erros: np.ndarray) -> pd.DataFrame:
    """Previsão recursiva das próximas semanas, com faixa de 80% a partir dos erros do teste."""
    historico = serie.copy()
    q10, q90 = np.quantile(erros, [0.1, 0.9])
    linhas = []
    for passo in range(1, semanas + 1):
        semana = historico.index[-1] + pd.Timedelta(weeks=1)
        valor = MODELOS[modelo](historico, semana)
        # a incerteza cresce com o horizonte: a faixa é ampliada pela raiz do número de passos
        fator = np.sqrt(passo)
        linhas.append({"semana": semana, "previsao": valor,
                       "minimo": max(valor + q10 * fator, 0.0), "maximo": valor + q90 * fator})
        historico = pd.concat([historico, pd.Series([valor], index=[semana])])
    return pd.DataFrame(linhas).set_index("semana")
