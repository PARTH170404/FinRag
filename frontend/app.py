"""
frontend/app.py — Streamlit chat UI for FinRAG.
Run with: streamlit run frontend/app.py
"""
import json
import requests
import streamlit as st

API_BASE = "http://localhost:8000/api/v1"

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FinRAG — Financial AI Assistant",
    page_icon="📊",
    layout="wide",
)

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📊 FinRAG")
    st.caption("Financial RAG Assistant")
    st.divider()

    # Upload documents
    st.subheader("📁 Upload Documents")
    uploaded = st.file_uploader(
        "Upload PDF or TXT",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    if st.button("Ingest Documents", type="primary", disabled=not uploaded):
        for f in uploaded:
            with st.spinner(f"Ingesting {f.name}…"):
                try:
                    resp = requests.post(
                        f"{API_BASE}/ingest",
                        files={"file": (f.name, f.getvalue(), f.type)},
                        timeout=120,
                    )
                    data = resp.json()
                    if resp.ok:
                        st.success(f"✅ {data['filename']}: {data['chunks_inserted']} chunks")
                    else:
                        st.error(f"❌ {data.get('detail', 'Unknown error')}")
                except Exception as e:
                    st.error(f"❌ Connection error: {e}")

    st.divider()

    # Knowledge base stats
    st.subheader("🗄️ Knowledge Base")
    if st.button("Refresh Stats"):
        try:
            resp = requests.get(f"{API_BASE}/stats", timeout=10)
            if resp.ok:
                stats = resp.json()
                st.metric("Total Chunks", stats.get("num_entities", 0))
                st.caption(f"Collection: `{stats.get('name')}`")
            else:
                st.warning("Could not fetch stats.")
        except Exception:
            st.warning("API not reachable.")

    st.divider()

    if st.button("🗑️ Reset Knowledge Base", type="secondary"):
        if st.session_state.get("confirm_reset"):
            try:
                resp = requests.delete(f"{API_BASE}/collection", timeout=10)
                if resp.ok:
                    st.success("Knowledge base cleared.")
                    st.session_state.messages = []
                    st.session_state.confirm_reset = False
            except Exception as e:
                st.error(str(e))
        else:
            st.session_state.confirm_reset = True
            st.warning("Click again to confirm reset.")

    st.divider()
    st.caption("Built with LangChain · Milvus · FastAPI")

# ─── Chat area ───────────────────────────────────────────────────────────────
st.title("💬 Ask questions about your financial documents")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Render history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg:
            with st.expander(f"📄 {len(msg['sources'])} source(s) used"):
                for i, src in enumerate(msg["sources"], 1):
                    st.markdown(
                        f"**[{i}] {src['source']}** — page {src['page']}  \n"
                        f"*Relevance: {src['score']:.3f}*  \n"
                        f"> {src['text']}"
                    )

# Chat input
if prompt := st.chat_input("e.g. What was the revenue in Q3 2023?"):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Stream assistant response
    with st.chat_message("assistant"):
        answer_placeholder = st.empty()
        sources_placeholder = st.empty()
        full_answer = ""
        sources = []

        try:
            with requests.post(
                f"{API_BASE}/query/stream",
                json={"question": prompt},
                stream=True,
                timeout=60,
            ) as resp:
                for line in resp.iter_lines():
                    if not line:
                        continue
                    line = line.decode("utf-8")
                    if line.startswith("data: "):
                        event = json.loads(line[6:])

                        if event["type"] == "sources":
                            sources = event["data"]

                        elif event["type"] == "token":
                            full_answer += event["data"]
                            answer_placeholder.markdown(full_answer + "▌")

                        elif event["type"] == "done":
                            answer_placeholder.markdown(full_answer)

                        elif event["type"] == "error":
                            st.error(f"Error: {event['data']}")

            # Show sources
            if sources:
                with st.expander(f"📄 {len(sources)} source(s) used"):
                    for i, src in enumerate(sources, 1):
                        st.markdown(
                            f"**[{i}] {src['source']}** — page {src['page']}  \n"
                            f"*Relevance: {src['score']:.3f}*  \n"
                            f"> {src['text']}"
                        )

        except requests.exceptions.ConnectionError:
            full_answer = "❌ Cannot connect to the API. Make sure `python main.py` is running."
            answer_placeholder.markdown(full_answer)

    # Save to history
    st.session_state.messages.append({
        "role":    "assistant",
        "content": full_answer,
        "sources": sources,
    })
