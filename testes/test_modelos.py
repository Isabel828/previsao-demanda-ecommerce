import numpy as np
import pandas as pd
import pytest

from src.modelos import MODELOS, avaliar, ingenuo, media_movel, prever_adiante, regressao, walk_forward, wape


def serie(valores, inicio="2017-01-02"):
    return pd.Series(valores, index=pd.date_range(inicio, periods=len(valores), freq="W-MON"), dtype=float)


def test_ingenuo_e_media_movel():
    s = serie([10, 20, 30, 40, 50])
    assert ingenuo(s) == 50
    assert media_movel(s) == 35


def test_wape():
    assert wape(np.array([100, 100]), np.array([90, 120])) == pytest.approx(15.0)


def test_regressao_aprende_tendencia_linear():
    s = serie(np.arange(100, 400, 10))
    proxima = s.index[-1] + pd.Timedelta(weeks=1)
    assert regressao(s, proxima) == pytest.approx(400, rel=0.02)


def test_walk_forward_nao_usa_o_futuro():
    s = serie([10] * 20 + [1000])
    previsoes = walk_forward(s, 1)
    # a última semana tem um salto; nenhum modelo pode ter visto esse valor
    for nome in MODELOS:
        assert previsoes[nome].iloc[0] < 100


def test_avaliacao_ordena_do_menor_erro():
    s = serie(np.arange(100, 400, 10))
    ranking = avaliar(walk_forward(s, 5))
    assert ranking[0].modelo == "Regressão com defasagens"
    assert ranking[0].wape <= ranking[-1].wape


def test_previsao_adiante_tem_faixa_coerente():
    s = serie(np.arange(100, 400, 10))
    futuro = prever_adiante(s, "Ingênuo (última semana)", 4, np.array([-20.0, -5.0, 5.0, 20.0]))
    assert len(futuro) == 4
    assert (futuro["minimo"] <= futuro["previsao"]).all()
    assert (futuro["previsao"] <= futuro["maximo"]).all()
    larguras = (futuro["maximo"] - futuro["minimo"]).to_numpy()
    assert (np.diff(larguras) > 0).all()
