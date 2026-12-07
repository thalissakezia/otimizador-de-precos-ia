# Otimizador de Preços com IA para Pequenos Negócios

App online que sugere o preço de venda de produtos com base no custo, no preço da concorrência e na categoria, usando machine learning. Também tem um chat com IA para tirar dúvidas sobre os dados enviados.

App online: https://otimizador-de-precos-ia-mjbrbzuepq8vjho3pjrfzc.streamlit.app/

## Como usar

1. Prepare um arquivo CSV com as colunas:

   `produto, categoria, preco_custo, vendas_30d, concorrente_preco_medio, data`

   O app tem um botão para baixar um CSV de exemplo nesse formato.
2. Faça upload do arquivo no app.
3. Veja o preço sugerido e a margem de cada produto.
4. Baixe o CSV com os preços sugeridos.

## Como funciona

O modelo é um Random Forest (Scikit-learn) treinado com os dados de `dados_exemplo.csv`. Ele aprende a relação entre:

- Preço de custo
- Preço médio dos concorrentes
- Categoria do produto

e o preço praticado. A categoria é tratada com One-Hot Encoding, então o app aceita categorias novas sem quebrar.

O chat usa a Groq (modelo openai/gpt-oss-120b). A IA recebe só um resumo calculado dos dados (totais, médias e categorias, em `analise_segura.py`) e responde em texto: nenhum código gerado pela IA é executado no servidor. Cada sessão pode fazer até 20 perguntas de até 500 caracteres.

## Tecnologias

- Python
- Streamlit
- Pandas
- Scikit-learn
- LangChain + Groq

## Rodar localmente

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

Thalissa Silva - [LinkedIn](https://linkedin.com/in/thalissakezia)

## Testes

```bash
pip install -r requirements.txt pytest
python -m pytest tests
```
