# Previsão de Demanda Semanal

**Previsão de pedidos por semana para planejar estoque, com validação honesta contra modelos simples**

`Python 3.12` · `pandas` · `scikit-learn` · `matplotlib` · `6 testes automatizados`

Previsão semanal de pedidos de um marketplace brasileiro, no total e nas 5 maiores categorias, com dados reais da Olist de jan/2017 a ago/2018. Três modelos são comparados com origem móvel (cada semana de teste é prevista só com as semanas anteriores), o de menor erro é escolhido por série e gera a previsão das próximas 4 semanas com uma faixa de incerteza.

<img src="graficos/previsao_total.png" alt="Pedidos por semana: valores reais, previsões do teste e previsão das próximas 4 semanas" width="820">

## Sumário

- [Problema](#problema)
- [Resultados](#resultados)
- [O que isso significa para o negócio](#o-que-isso-significa-para-o-negócio)
- [Modelos](#modelos)
- [Validação](#validação)
- [Tecnologias](#tecnologias)
- [Estrutura do projeto](#estrutura-do-projeto)
- [Instalação e execução](#instalação-e-execução)
- [Decisões técnicas](#decisões-técnicas)
- [Testes automatizados](#testes-automatizados)
- [Limitações](#limitações)
- [Licença](#licença)

## Problema

Quem vende precisa decidir toda semana quanto comprar. Comprar demais prende dinheiro em estoque parado; comprar de menos perde venda. Uma previsão de demanda só ajuda se for comparada com o que já se faz sem modelo, como repetir a semana anterior. Sem essa comparação, não dá para saber se o modelo acrescenta alguma coisa.

## Resultados

Erro nas 16 semanas de teste (mai a ago/2018), medido pelo WAPE: erro absoluto total dividido pelo volume total.

| Série | Modelo escolhido | Erro do escolhido | Erro do ingênuo |
|---|---|---|---|
| Total de pedidos | Regressão com defasagens | 14,2% | 15,0% |
| Cama, mesa e banho | Regressão com defasagens | 20,2% | 20,7% |
| Beleza e saúde | Ingênuo (última semana) | 22,0% | 22,0% |
| Esporte e lazer | Regressão com defasagens | 18,9% | 20,2% |
| Móveis e decoração | Ingênuo (última semana) | 20,6% | 20,6% |
| Informática e acessórios | Regressão com defasagens | 21,2% | 21,4% |

<img src="graficos/erros_por_serie.png" alt="Erro de previsão por série, modelo escolhido contra o ingênuo" width="820">

1. **A regressão ganhou em 4 das 6 séries, mas por pouco.** No total de pedidos, o erro caiu de 15,0% para 14,2%. Em duas categorias, repetir a semana anterior foi tão bom quanto qualquer modelo.
2. **Categorias são mais difíceis de prever que o total.** O erro fica entre 19% e 22% por categoria, contra 14% no total, porque séries menores oscilam mais.
3. **A primeira Black Friday não era previsível.** Na semana de 20/11/2017, houve 2.973 pedidos. Com o histórico até a semana anterior, os modelos previam entre 1.088 e 1.283: a demanda foi 2,3 vezes a da semana anterior. Como a base tem menos de dois anos, não existe uma Black Friday anterior para o modelo aprender.

Previsão das próximas 4 semanas e faixas de 80% em [`resultados/previsao_4_semanas.csv`](resultados/previsao_4_semanas.csv). A avaliação completa, com o erro de cada modelo, está em [`resultados/avaliacao.csv`](resultados/avaliacao.csv).

## O que isso significa para o negócio

| Situação | Recomendação |
|---|---|
| Planejamento semanal do total | Usar a regressão, com a faixa de 80% para definir o estoque de segurança |
| Categorias em que o ingênuo empatou | Manter a regra simples (última semana), que é mais fácil de explicar e de manter |
| Datas promocionais | Não confiar no modelo: planejar com um multiplicador definido pelo negócio (em 2017, a Black Friday teve 2,3 vezes a semana anterior) e reavaliar quando houver dois anos de histórico |
| Erro de 20% nas categorias | Combinar a previsão com informação do time comercial (campanhas, ruptura de fornecedor) antes de fechar a compra |

## Modelos

| Modelo | Como prevê |
|---|---|
| Ingênuo | Repete a semana anterior. É a referência mínima que qualquer modelo precisa superar |
| Média móvel de 4 semanas | Média das últimas 4 semanas |
| Regressão com defasagens | Ridge com os valores das 2 semanas anteriores e marcadores da semana promocional e da semana seguinte |

## Validação

- **Origem móvel (walk-forward):** para cada uma das 16 semanas de teste, os modelos são treinados de novo só com as semanas anteriores. Nenhuma informação do futuro entra no treino.
- **WAPE como métrica principal:** é estável mesmo em semanas de volume baixo, ao contrário do MAPE. O MAE (erro médio em pedidos) também é registrado.
- **Faixa de 80%:** vem dos erros observados no teste e cresce com o horizonte (pela raiz do número de semanas à frente).

## Tecnologias

| Tecnologia | Uso |
|---|---|
| pandas e NumPy | Séries semanais e métricas |
| scikit-learn | Regressão Ridge |
| matplotlib | Gráficos |
| DuckDB | Agregação dos dados brutos em semanas |
| pytest e GitHub Actions | Testes a cada envio |

## Estrutura do projeto

```
previsao-demanda-ecommerce/
├── dados/vendas_semanais.csv    # Pedidos por semana: total e 5 categorias
├── src/
│   ├── preparar_dados.py        # Gera o CSV semanal a partir da base bruta (opcional)
│   ├── modelos.py               # Modelos, walk-forward, métricas e previsão adiante
│   └── avaliar.py               # Avalia, escolhe o modelo, prevê e gera os gráficos
├── resultados/                  # Avaliação e previsão em CSV
├── graficos/
└── testes/test_modelos.py
```

## Instalação e execução

```bash
git clone https://github.com/Isabel828/previsao-demanda-ecommerce.git
cd previsao-demanda-ecommerce
pip install -r requirements.txt
python -m src.avaliar
```

O arquivo semanal já está no repositório. Para gerá-lo de novo a partir da base bruta, baixe o [dataset da Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), coloque os CSVs em `dados/brutos/` e rode `python -m src.preparar_dados`.

## Decisões técnicas

| Decisão | Motivo |
|---|---|
| Período de 02/01/2017 a 19/08/2018 | Antes disso a base tem poucos pedidos; depois, a coleta termina e as semanas ficam incompletas |
| Pedidos cancelados e indisponíveis fora da conta | Não representam demanda atendida |
| Só 2 defasagens e sem sazonalidade anual | Mais defasagens e termos de sazonalidade foram testados e aumentaram o erro: com 85 semanas, não há dois ciclos anuais para aprender |
| Modelo escolhido por série | Cada categoria se comporta de um jeito; forçar o mesmo modelo para todas piora o resultado |
| Comparação sempre contra o ingênuo | Mostra quanto o modelo realmente acrescenta |

## Testes automatizados

```bash
python -m pytest
```

Os 6 testes conferem: modelos ingênuo e média móvel, cálculo do WAPE, regressão aprendendo uma tendência linear, walk-forward sem usar o futuro, ordenação da avaliação e faixa de previsão coerente e crescente com o horizonte.

## Limitações

- Menos de dois anos de dados: a sazonalidade anual e datas como a Black Friday não podem ser aprendidas.
- A previsão é de pedidos, não de unidades por produto; para estoque de um item específico seria preciso descer ao nível do produto.
- Não há variáveis externas (preço, campanhas, frete), que costumam explicar boa parte da variação.

## Licença

Código sob a licença MIT. Dados do [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), sob a licença CC BY-NC-SA 4.0.

## Autora

**Isabel Conceição Sousa** · [LinkedIn](https://www.linkedin.com/in/isabel-sousa-49b588197/) · [GitHub](https://github.com/Isabel828) · [Portfólio](https://isabel828.github.io)
