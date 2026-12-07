import os

import pandas as pd
import streamlit as st

from analise_segura import (
    LIMITE_PERGUNTA,
    LIMITE_PERGUNTAS_POR_SESSAO,
    perguntar,
    resumir_dataframe,
    validar_pergunta,
)
from modelo import FEATURES, treinar_modelo

MODELO_IA = "openai/gpt-oss-120b"

st.set_page_config(page_title="Otimizador de Preços com IA")


@st.cache_resource
def carregar_modelo():
    return treinar_modelo("dados_exemplo.csv")


def chave_groq():
    chave = os.getenv("GROQ_API_KEY")
    if chave:
        return chave
    try:
        return st.secrets.get("GROQ_API_KEY")
    except Exception:
        return None


def encontrar_colunas(df):
    opcoes = {
        "preco_custo": ["custo", "cost"],
        "concorrente_preco_medio": ["concorr", "competitor"],
        "categoria": ["categoria", "category", "tipo", "type"],
    }
    return {
        alvo: next((c for c in df.columns if any(op in c.lower() for op in lista)), None)
        for alvo, lista in opcoes.items()
    }


def main():
    st.title("Otimizador de Preços com IA")
    st.caption("Sugestão de preço com machine learning e chat sobre os dados (Groq)")

    with open("dados_exemplo.csv", "rb") as f:
        st.download_button("Baixar CSV de exemplo", f, file_name="dados_exemplo.csv")

    arquivo = st.file_uploader("Envie seu arquivo CSV", type=["csv"])
    if arquivo is None:
        st.info("Envie um arquivo CSV para começar.")
        return

    try:
        df = pd.read_csv(arquivo)
    except Exception as e:
        st.error(f"Erro ao ler o CSV: {e}")
        return

    with st.expander("Visualizar dados", expanded=True):
        st.dataframe(df.head(100))

    colunas = encontrar_colunas(df)
    faltando = [k for k, v in colunas.items() if v is None]
    if faltando:
        st.error(f"Colunas não encontradas no CSV: {', '.join(faltando)}. Renomeie ou ajuste seu arquivo.")
        return

    dados = df.dropna(subset=list(colunas.values())).copy()
    X = dados[list(colunas.values())].rename(columns={v: k for k, v in colunas.items()})[FEATURES]

    try:
        modelo = carregar_modelo()
        dados["preco_sugerido"] = modelo.predict(X).round(2)
    except Exception as e:
        st.error(f"Erro ao rodar o modelo: {e}")
        return

    custo = dados[colunas["preco_custo"]]
    dados["margem_sugerida_%"] = ((dados["preco_sugerido"] - custo) / dados["preco_sugerido"] * 100).round(1)

    st.subheader("Preços sugeridos")
    st.dataframe(dados)
    st.download_button(
        "Baixar CSV com preços sugeridos",
        dados.to_csv(index=False).encode("utf-8"),
        file_name="precos_sugeridos.csv",
    )

    st.subheader("Chat com IA sobre os dados")
    chave = chave_groq()
    if not chave:
        st.info("Configure GROQ_API_KEY nos secrets para ativar o chat.")
        return

    st.caption(
        "A IA recebe só um resumo calculado dos dados (totais, médias, categorias) "
        "e não executa código no servidor."
    )
    feitas = st.session_state.get("perguntas_feitas", 0)
    if feitas >= LIMITE_PERGUNTAS_POR_SESSAO:
        st.warning("Limite de perguntas desta sessão atingido. Recarregue a página para continuar.")
        return

    pergunta = st.text_input("Pergunte algo sobre seus dados:", max_chars=LIMITE_PERGUNTA)
    if pergunta:
        erro = validar_pergunta(pergunta)
        if erro:
            st.warning(erro)
            return

        from langchain_groq import ChatGroq

        try:
            llm = ChatGroq(model=MODELO_IA, api_key=chave, temperature=0)
            with st.spinner("Consultando a IA..."):
                resposta = perguntar(llm, pergunta, [resumir_dataframe(dados, "seus dados")])
            st.session_state["perguntas_feitas"] = feitas + 1
            st.info(resposta or "A IA não encontrou resposta nesses dados.")
        except Exception as e:
            st.error(f"Erro no chat: {e}")

if __name__ == "__main__":
    main()
