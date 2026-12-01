"""RAG Learning Lab — Production RAG Workspace & Interactive Engineering Platform."""

import json
import sys
from pathlib import Path

import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.conversations import ConversationStore, chat_with_rag  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.evaluation import evaluate_retrieval  # noqa: E402
from app.experiments import ExperimentTracker  # noqa: E402
from app.indexing import process_documents  # noqa: E402
from app.rag_pipeline import ask_question  # noqa: E402
from app.registry import DocumentRegistry  # noqa: E402
from app.reranking import rerank_documents  # noqa: E402
from app.retrieval import retrieve_documents  # noqa: E402
from app.ui.learning_labs import render_learning_lab  # noqa: E402
from app.vector_store import ChromaVectorStore  # noqa: E402

st.set_page_config(page_title="RAG Learning Lab", page_icon="🧠", layout="wide")

if "session_id" not in st.session_state:
    st.session_state.session_id = ConversationStore().create_session()
if "recent_traces" not in st.session_state:
    st.session_state.recent_traces = []

settings = get_settings()

st.sidebar.title("RAG Learning Lab")
page = st.sidebar.radio(
    "Workspace",
    [
        "RAG Chat & Citations",
        "Knowledge Base & Ingestion",
        "Retrieval Debugger",
        "Evaluation & Experiments",
        "Observability & Health",
        "Interactive Learning Lab",
    ],
)

with st.sidebar.expander("Model & Retrieval Config", expanded=False):
    selected_model = st.text_input("Ollama Model", value=settings.llm_model)
    selected_temp = st.slider("Temperature", 0.0, 1.0, float(settings.llm_temperature), 0.05)
    selected_strategy = st.selectbox("Retrieval Strategy", ["hybrid", "dense", "sparse"])

if page == "RAG Chat & Citations":
    st.header("RAG Chat & Verifiable Citations")
    col_cfg1, col_cfg2, col_cfg3 = st.columns([2, 1, 1])
    use_conv = col_cfg1.toggle("Conversational Session Memory", value=True)
    top_k = col_cfg2.slider("Top-K", 1, 10, settings.top_k)
    if col_cfg3.button("New Session"):
        st.session_state.session_id = ConversationStore().create_session()
        st.rerun()

    if use_conv:
        for msg in ConversationStore().get_history(st.session_state.session_id):
            with st.chat_message(msg["role"]):
                st.write(msg["content"])

    question = st.chat_input("Ask a question about your indexed documents...")
    if question:
        with st.chat_message("user"):
            st.write(question)
        with st.spinner("Running RAG pipeline..."):
            if use_conv:
                result = chat_with_rag(
                    question,
                    session_id=st.session_state.session_id,
                    top_k=top_k,
                    model_name=selected_model,
                    temperature=selected_temp,
                    retrieval_strategy=selected_strategy,
                )
            else:
                result = ask_question(
                    question,
                    top_k=top_k,
                    model_name=selected_model,
                    temperature=selected_temp,
                    retrieval_strategy=selected_strategy,
                )

        st.session_state.recent_traces.insert(0, result)
        with st.chat_message("assistant"):
            st.write(result["answer"])
            rel = result.get("reliability", {})
            st.caption(
                f"Route: `{result['route']}` | Reliability ({rel.get('score_type', 'heuristic')}): "
                f"**{rel.get('assessment', 'n/a')}** ({rel.get('score', 0.0)}) | "
                f"Latency: `{result['latency_ms']} ms` | Trace: `{result['trace_id'][:12]}`"
            )
            if result.get("invalid_citations"):
                st.warning(f"Flagged unverified citation markers: {result['invalid_citations']}")
            if result.get("citations"):
                with st.expander(f"Verified Citations ({len(result['citations'])})"):
                    for cite in result["citations"]:
                        page_str = f" (p.{cite['page']})" if cite.get("page") is not None else ""
                        st.markdown(f"**[{cite['citation_id']}] {cite['source']}{page_str}**")
                        st.caption(cite["evidence"])
            elif result.get("sources"):
                with st.expander(f"Retrieved Context Pool ({len(result['sources'])})"):
                    for src in result["sources"]:
                        st.markdown(f"**{src['metadata'].get('source', 'unknown')}**")
                        st.caption(src["chunk"][:250])

elif page == "Knowledge Base & Ingestion":
    st.header("Knowledge Base & Document Management")
    uploaded = st.file_uploader(
        "Upload document to watch_folder/",
        type=[ext.lstrip(".") for ext in settings.supported_extensions],
    )
    if uploaded is not None and st.button("Save & Index Upload"):
        safe_name = Path(uploaded.name).name
        settings.watch_folder.mkdir(parents=True, exist_ok=True)
        (settings.watch_folder / safe_name).write_bytes(uploaded.getvalue())
        res = process_documents(incremental=True)
        st.success(f"Uploaded `{safe_name}` and synced index.")
        st.json(res)

    c1, c2 = st.columns(2)
    if c1.button("Run Incremental Sync", type="primary"):
        with st.spinner("Syncing watch_folder/..."):
            res = process_documents(incremental=True)
        st.json(res)
    if c2.button("Force Full Rebuild"):
        with st.spinner("Rebuilding vector index..."):
            res = process_documents(force_rebuild=True)
        st.json(res)

    st.subheader("Document Registry")
    rows = DocumentRegistry().list_all()
    if rows:
        st.dataframe(rows, use_container_width=True)
    else:
        st.info("Registry is empty. Run Incremental Sync or Force Full Rebuild to register watch_folder/ documents.")

elif page == "Retrieval Debugger":
    st.header("Retrieval & Reranking Debugger")
    q = st.text_input("Query", "What is Extreme Programming (XP)?")
    k = st.slider("Top-K", 1, 10, 3)
    if st.button("Compare Strategies", type="primary"):
        vs = ChromaVectorStore()
        c_dense, c_sparse, c_hybrid, c_rerank = st.columns(4)
        for col, title, strat, do_rerank in [
            (c_dense, "Dense", "dense", False),
            (c_sparse, "Sparse (BM25)", "sparse", False),
            (c_hybrid, "Hybrid (RRF)", "hybrid", False),
            (c_rerank, "Hybrid + Rerank", "hybrid", True),
        ]:
            with col:
                st.subheader(title)
                pool = 10 if do_rerank else k
                res = retrieve_documents(q, vs.collection, top_k=pool, strategy=strat)
                if do_rerank:
                    res = rerank_documents(q, res, top_k=k)
                for i, r in enumerate(res, 1):
                    st.markdown(f"**#{i}** `{Path(str(r['metadata'].get('source', ''))).name}`")
                    st.caption(r["chunk"][:180])

elif page == "Evaluation & Experiments":
    st.header("Evaluation Dashboard & Experiment Laboratory")
    col1, col2 = st.columns(2)
    strat = col1.selectbox("Strategy", ["hybrid", "dense", "sparse"])
    rerank = col2.checkbox("Enable Reranking", value=True)
    if st.button("Run & Log Experiment on bcs506_v1.json", type="primary"):
        with st.spinner("Evaluating..."):
            exp = ExperimentTracker().run_retrieval_experiment(
                name=f"{strat}{'_rerank' if rerank else ''}",
                dataset_path="eval/datasets/bcs506_v1.json",
                retrieval_strategy=strat,
                top_k=3,
                rerank=rerank,
            )
        st.success(f"Logged experiment `{exp['experiment_id']}`")
        st.json(exp)

    if st.button("Run Quick Retrieval Evaluation (No Log)"):
        vs = ChromaVectorStore()
        summary = evaluate_retrieval(
            "eval/datasets/bcs506_v1.json",
            retriever_fn=lambda q, k: retrieve_documents(q, vs.collection, top_k=k, strategy=strat),
            top_k=3,
        )
        st.json(summary.model_dump(exclude={"case_results"}))

    st.subheader("Saved Experiment Runs")
    exps = ExperimentTracker().list_experiments()
    if exps:
        st.dataframe(exps, use_container_width=True)

    reports_dir = Path("eval/reports")
    if reports_dir.exists():
        st.subheader("Saved Baseline Reports")
        reports = []
        for p in sorted(reports_dir.glob("*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            d.pop("case_results", None)
            d["report_file"] = p.name
            reports.append(d)
        if reports:
            st.dataframe(reports, use_container_width=True)

elif page == "Observability & Health":
    st.header("Observability, Traces & System Health")
    vs = ChromaVectorStore()
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Vector Store Health")
        st.json(vs.health_check())
    with c2:
        st.subheader("Local Ollama Models")
        try:
            resp = requests.get(settings.ollama_tags_url, timeout=3)
            models = [m["name"] for m in resp.json().get("models", [])] if resp.status_code == 200 else []
            st.success(f"Ollama reachable ({len(models)} models)")
            st.write(models)
        except Exception as exc:
            st.error(f"Ollama unreachable: {exc}")

    st.subheader("Recent Request Traces")
    if st.session_state.recent_traces:
        for tr in st.session_state.recent_traces[:10]:
            with st.expander(f"Trace `{tr['trace_id'][:12]}` | {tr['route']} | {tr['latency_ms']} ms"):
                st.dataframe(tr["stages"], use_container_width=True)
    else:
        st.info("Submit a query in RAG Chat to inspect live request stage traces.")

elif page == "Interactive Learning Lab":
    render_learning_lab()
