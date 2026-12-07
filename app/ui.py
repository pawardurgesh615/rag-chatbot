"""Streamlit chat UI.  PYTHONPATH=src streamlit run app/ui.py"""
import streamlit as st

from rag.pipeline import RAGPipeline

st.set_page_config(page_title="Docs Chatbot", page_icon="📄")
st.title("📄 Ask your documents")


@st.cache_resource
def load():
    return RAGPipeline.from_disk()


try:
    rag = load()
except FileNotFoundError:
    st.error("Index not found. Run `python -m rag.ingest` first.")
    st.stop()

if "history" not in st.session_state:
    st.session_state.history = []

for role, content, sources in st.session_state.history:
    with st.chat_message(role):
        st.markdown(content)

if q := st.chat_input("Ask a question about the documents"):
    with st.chat_message("user"):
        st.markdown(q)
    ans = rag.ask(q)
    with st.chat_message("assistant"):
        st.markdown(ans.text)
        for s in ans.sources:
            with st.expander(f"[{s['n']}] {s['source']} (score {s['score']})"):
                st.write(s["text"])
    st.session_state.history += [("user", q, []), ("assistant", ans.text, ans.sources)]
