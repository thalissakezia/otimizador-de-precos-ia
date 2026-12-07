# Otimizador de preços para pequenos negócios

Envie a planilha de produtos e receba, para cada item, um preço de venda sugerido e a margem resultante, com base no custo, no preço médio da concorrência e na categoria. O resultado sai em CSV, pronto para conferir no Excel.

**[Usar o app](https://otimizador-de-precos-ia-mjbrbzuepq8vjho3pjrfzc.streamlit.app/)**

## Problema

Pequenos comércios costumam definir preço "no olho" e descobrem a margem real só no fim do mês. Ter custo, concorrência e margem lado a lado, por produto, evita vender abaixo do que se precisa.

## Como usar

1. Monte um CSV com as colunas `produto, categoria, preco_custo, vendas_30d, concorrente_preco_medio, data`. O app tem um botão para baixar um exemplo nesse formato.
2. Envie o arquivo.
3. Confira o preço sugerido e a margem de cada produto.
4. Baixe o CSV com os resultados.

O app também tem um chat com IA para tirar dúvidas sobre os dados enviados. A IA recebe só um resumo calculado dos dados (totais, médias e categorias, em `analise_segura.py`) e responde em texto: nenhum código gerado por ela é executado no servidor. Cada sessão pode fazer até 20 perguntas de até 500 caracteres.

## O que este projeto mostra

- **Validação da entrada:** o app procura as colunas necessárias, mesmo com nomes parecidos, e avisa quais faltam antes de calcular.
- **Indicador de negócio:** margem sugerida (%) calculada para cada produto.
- **Modelo de regressão** (Random Forest, scikit-learn) com tratamento de categoria que aceita categorias novas sem quebrar.
- **Entrega utilizável:** resultado em CSV para quem trabalha no Excel.

## Limitação conhecida

O modelo é treinado com os 100 registros de `dados_exemplo.csv`, que são dados de demonstração. Por isso o preço sugerido serve como exercício e referência, não como recomendação real. Para uso de verdade, ele precisa ser treinado com o histórico de vendas da própria loja.

## Testes

```bash
pip install -r requirements.txt pytest
python -m pytest tests
```

## Tecnologias

Python · pandas · scikit-learn · Streamlit · LangChain + Groq

## Rodar no computador

```bash
git clone https://github.com/thalissakezia/otimizador-de-precos-ia.git
cd otimizador-de-precos-ia
pip install -r requirements.txt
streamlit run app.py
```

Para ativar o chat, crie `.streamlit/secrets.toml` com:

```toml
GROQ_API_KEY = "sua_chave_da_groq"
```

## Autora

Thalissa Silva · [LinkedIn](https://linkedin.com/in/thalissakezia)
