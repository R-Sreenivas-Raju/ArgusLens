# app.py — ArgusLens
# Production-grade RAG application with:
#   - Google Gemini 1.5 Flash (via LangChain LCEL)
#   - Hybrid retrieval: BM25 + FAISS + Reciprocal Rank Fusion
#   - BGE cross-encoder reranking (ContextualCompressionRetriever)
#   - Persistent multi-turn conversational memory
#   - Query-type router (LLM vs deterministic)
#   - Per-response source attribution (document + page/row)

import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# LangChain
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Local modules
from ingest import load_and_chunk
from retriever import build_retriever, load_retriever_from_store
from query_router import (
    classify_query,
    resolve_eligibility,
    resolve_max_amount,
    ROUTE_ELIGIBILITY,
    ROUTE_MAX_AMOUNT,
    ROUTE_GENERAL,
)

# Load .env file (API key)
load_dotenv()

# -------------------------------------------------------------------
# Page Config — must be first Streamlit call
# -------------------------------------------------------------------
st.set_page_config(
    page_title="ArgusLens",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------------------------------------------------------------
# Styling
# -------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #0a0f1e 0%, #0d1b2a 50%, #0f2240 100%);
        background-attachment: fixed;
    }

    [data-testid="stHeader"] {
        background: rgba(0, 0, 0, 0);
    }

    .block-container {
        background: rgba(10, 20, 40, 0.75);
        border: 1px solid rgba(99, 179, 237, 0.15);
        border-radius: 16px;
        padding: 2rem 2.5rem;
        backdrop-filter: blur(12px);
        box-shadow: 0 8px 40px rgba(0, 0, 0, 0.4);
    }

    [data-testid="stSidebar"] > div:first-child {
        background: rgba(8, 16, 32, 0.9);
        border-right: 1px solid rgba(99, 179, 237, 0.12);
        backdrop-filter: blur(12px);
    }

    /* Chat bubbles */
    [data-testid="stChatMessage"] {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.07);
        border-radius: 12px;
        margin-bottom: 0.75rem;
        padding: 0.5rem;
    }

    /* Input box */
    [data-testid="stChatInputTextArea"] textarea {
        background: rgba(255, 255, 255, 0.06) !important;
        border: 1px solid rgba(99, 179, 237, 0.3) !important;
        border-radius: 10px !important;
        color: #e2e8f0 !important;
        font-family: 'Inter', sans-serif !important;
    }

    /* Source badge */
    .source-badge {
        display: inline-block;
        background: rgba(99, 179, 237, 0.12);
        border: 1px solid rgba(99, 179, 237, 0.3);
        border-radius: 6px;
        padding: 2px 8px;
        font-size: 0.75rem;
        color: #90cdf4;
        margin: 2px;
        font-family: monospace;
    }

    /* Route label */
    .route-label {
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        padding: 2px 8px;
        border-radius: 4px;
        margin-bottom: 4px;
        display: inline-block;
    }
    .route-llm    { background: rgba(154, 117, 255, 0.15); color: #b794f4; border: 1px solid rgba(154,117,255,0.3); }
    .route-rule   { background: rgba(72, 187, 120, 0.15);  color: #68d391; border: 1px solid rgba(72,187,120,0.3); }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(99,179,237,0.3); border-radius: 3px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# -------------------------------------------------------------------
# Session State Initialization
# -------------------------------------------------------------------
defaults = {
    "retriever": None,
    "vectorstore": None,
    "chunks": None,
    "chat_history": [],      # LangChain messages passed to the LLM
    "chat_display": [],      # {role, content, sources} for rendering history
    "gemini_ready": False,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# -------------------------------------------------------------------
# Helper: Build LLM + LCEL chain
# -------------------------------------------------------------------
def get_llm(api_key: str):
    return ChatGoogleGenerativeAI(
        model="gemini-3.1-flash-lite",
        google_api_key=api_key,
        temperature=0.2,
    )


def condense_question(llm, question: str, chat_history: list) -> str:
    """
    Rewrites a follow-up question into a fully standalone question
    using the conversation history, so the retriever gets proper context.
    e.g. 'What about education loans?' -> 'What are the foreclosure charges on an education loan?'
    """
    if not chat_history:
        return question
    condense_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Given the conversation history below and a follow-up question, "
            "rewrite the follow-up into a fully standalone question that captures "
            "all necessary context from the history. "
            "Output ONLY the rephrased question, nothing else.",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "Follow-up question: {question}"),
    ])
    chain = condense_prompt | llm | StrOutputParser()
    return chain.invoke({"question": question, "chat_history": chat_history})


def build_rag_chain(llm, retriever):
    """
    Builds a memory-aware LCEL RAG chain.
    Context comes from the hybrid retriever (using condensed question).
    History comes from session state for multi-turn awareness.
    """
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are ArgusLens, a precise banking document assistant. "
            "Answer ONLY using the provided context. "
            "If the answer is not in the context, say: "
            "'I cannot find this in the uploaded documents.' "
            "Be concise and accurate.",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ])

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # Note: context is retrieved using the condensed_question (passed separately)
    # but the original question is shown to the LLM for natural response phrasing
    chain = (
        RunnablePassthrough.assign(
            context=lambda x: format_docs(retriever.invoke(x["condensed_question"])),
        )
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain


# -------------------------------------------------------------------
# Sidebar
# -------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🔍 ArgusLens")
    st.caption("Banking Document Intelligence")
    st.markdown("---")

    # Gemini API Key
    st.markdown("### API Key")
    env_key = os.getenv("GEMINI_API_KEY", "")
    api_key_input = st.text_input(
        "Gemini API Key",
        value=env_key,
        type="password",
        placeholder="Paste your key here",
        help="Get a free key at aistudio.google.com",
        key="api_key_input",
    )
    active_api_key = api_key_input.strip() if api_key_input.strip() else env_key.strip()

    if active_api_key:
        st.success("API key loaded", icon="✅")
        st.session_state.gemini_ready = True
    else:
        st.warning("Enter your Gemini API key to begin")
        st.session_state.gemini_ready = False

    st.markdown("---")

    # Document Loading
    st.markdown("### Documents")
    uploaded_files = st.file_uploader(
        "Upload files (PDF, TXT, CSV)",
        type=["pdf", "txt", "csv"],
        accept_multiple_files=True,
        key="file_uploader",
    )

    if st.button("Load Pre-Embedded Docs", use_container_width=True):
        data_dir = Path("data")
        if data_dir.exists():
            with st.spinner("Loading documents and building retriever..."):
                try:
                    all_chunks = []
                    for f in data_dir.rglob("*.*"):
                        try:
                            all_chunks.extend(load_and_chunk(str(f)))
                        except Exception:
                            pass
                    retriever, vs = load_retriever_from_store(
                        "vector_store", all_chunks
                    )
                    st.session_state.retriever = retriever
                    st.session_state.vectorstore = vs
                    st.session_state.chunks = all_chunks
                    st.success(f"Loaded {len(all_chunks)} chunks from /data")
                except Exception as e:
                    st.error(f"Error: {e}")
        else:
            st.error("No /data directory found.")

    if uploaded_files:
        with st.spinner("Processing uploaded files..."):
            all_chunks = []
            with tempfile.TemporaryDirectory() as tmp_dir:
                for f in uploaded_files:
                    tmp_path = os.path.join(tmp_dir, f.name)
                    with open(tmp_path, "wb") as out:
                        out.write(f.getvalue())
                    try:
                        all_chunks.extend(load_and_chunk(tmp_path))
                    except Exception as e:
                        st.error(f"Could not process {f.name}: {e}")

            if all_chunks:
                retriever, vs = build_retriever(all_chunks)
                st.session_state.retriever = retriever
                st.session_state.vectorstore = vs
                st.session_state.chunks = all_chunks
                st.success(f"Indexed {len(all_chunks)} chunks")

    st.markdown("---")

    if st.button("Clear Conversation", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

    # Status
    st.markdown("### Status")
    doc_status = "Ready" if st.session_state.retriever else "No documents loaded"
    llm_status = "Ready" if st.session_state.gemini_ready else "API key missing"
    st.markdown(f"**Documents:** {doc_status}")
    st.markdown(f"**LLM:** {llm_status}")

# -------------------------------------------------------------------
# Main UI
# -------------------------------------------------------------------
st.markdown("# 🔍 ArgusLens")
st.caption("Two-stage hybrid RAG · Gemini 3.1 Flash Lite · BGE Reranker · Conversational Memory")
st.markdown("---")

# Show chat history with sources
for entry in st.session_state.chat_display:
    with st.chat_message(entry["role"]):
        st.markdown(entry["content"])
        if entry["role"] == "assistant" and entry.get("sources"):
            with st.expander("📎 Sources", expanded=False):
                for i, doc in enumerate(entry["sources"], 1):
                    src = doc.metadata.get("source", "Unknown")
                    page = doc.metadata.get("page", doc.metadata.get("row", "—"))
                    filename = Path(src).name if src != "Unknown" else src
                    loc = f"page {page + 1}" if isinstance(page, int) and "row" not in doc.metadata else (f"row {page}" if page != "—" else "")
                    label = f"{filename}" + (f" · {loc}" if loc else "")
                    st.markdown(f'<span class="source-badge">{i}. {label}</span>', unsafe_allow_html=True)
                    st.caption(doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content)
                    if i < len(entry["sources"]):
                        st.markdown("---")

# Chat input
if prompt := st.chat_input("Ask anything about your documents..."):

    # Guard: need both retriever and API key
    if not st.session_state.retriever:
        st.warning("Please load documents first using the sidebar.")
        st.stop()
    if not st.session_state.gemini_ready:
        st.warning("Please enter your Gemini API key in the sidebar.")
        st.stop()

    # Show user message
    with st.chat_message("user"):
        st.markdown(prompt)

    # Add to history
    st.session_state.chat_history.append(HumanMessage(content=prompt))
    st.session_state.chat_display.append({"role": "user", "content": prompt, "sources": []})

    with st.chat_message("assistant"):
        # --- Query Router ---
        intent = classify_query(prompt)
        route = intent["route"]

        if route in (ROUTE_ELIGIBILITY, ROUTE_MAX_AMOUNT):
            # Deterministic path — retrieve context, apply rule extraction
            with st.spinner("Checking eligibility data..."):
                context_docs = st.session_state.retriever.invoke(
                    f"{intent['loan_type']} loan eligibility"
                )
                context_text = "\n\n".join(d.page_content for d in context_docs)

                if route == ROUTE_ELIGIBILITY:
                    answer = resolve_eligibility(intent, context_text)
                else:
                    answer = resolve_max_amount(intent, context_text)

            st.markdown(
                '<span class="route-label route-rule">Rule-Based · Deterministic</span>',
                unsafe_allow_html=True,
            )
            st.markdown(answer)
            source_docs = context_docs

        else:
            # LLM path — hybrid retrieval + Gemini generation
            with st.spinner("Searching documents and generating answer..."):
                llm = get_llm(active_api_key)
                chain = build_rag_chain(llm, st.session_state.retriever)

                # Step 1: Condense follow-up question into standalone question for retrieval
                history_so_far = st.session_state.chat_history[:-1]
                condensed = condense_question(llm, prompt, history_so_far)

                # Step 2: Retrieve using condensed question, answer using original
                answer = chain.invoke({
                    "question": prompt,
                    "condensed_question": condensed,
                    "chat_history": history_so_far,
                })

                # Get source docs for attribution (using condensed question)
                source_docs = st.session_state.retriever.invoke(condensed)

            st.markdown(
                '<span class="route-label route-llm">Gemini 3.1 Flash Lite · RAG</span>',
                unsafe_allow_html=True,
            )
            st.markdown(answer)

        # --- Source Attribution (current response) ---
        if source_docs:
            with st.expander("📎 Sources Retrieved", expanded=False):
                for i, doc in enumerate(source_docs, 1):
                    src = doc.metadata.get("source", "Unknown")
                    page = doc.metadata.get("page", doc.metadata.get("row", "—"))
                    filename = Path(src).name if src != "Unknown" else src
                    loc = f"page {page + 1}" if isinstance(page, int) and "row" not in doc.metadata else (f"row {page}" if page != "—" else "")
                    label = f"{filename}" + (f" · {loc}" if loc else "")
                    st.markdown(
                        f'<span class="source-badge">{i}. {label}</span>',
                        unsafe_allow_html=True,
                    )
                    st.caption(doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content)
                    if i < len(source_docs):
                        st.markdown("---")

        # Add to both history stores
        st.session_state.chat_history.append(AIMessage(content=answer))
        st.session_state.chat_display.append({
            "role": "assistant",
            "content": answer,
            "sources": source_docs,
        })