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
from app.ontology.graph_store import OntologyGraphStore  # noqa: E402
from app.rag_pipeline import stream_ask_question  # noqa: E402
from app.registry import DocumentRegistry  # noqa: E402
from app.reranking import rerank_documents  # noqa: E402
from app.retrieval import retrieve_documents  # noqa: E402
from app.ui.learning_labs import render_learning_lab  # noqa: E402
from app.ui.visualizations import (  # noqa: E402
    build_experiment_comparison_chart,
    build_stage_latency_chart,
    highlight_evidence_html,
)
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
        "Enterprise Ontology & Graph",
        "Evaluation & Experiments",
        "Observability & Health",
        "Interactive Learning Lab",
    ],
)

with st.sidebar.expander("Model & Retrieval Config", expanded=False):
    selected_model = st.text_input("Ollama Model", value=settings.llm_model)
    selected_temp = st.slider("Temperature", 0.0, 1.0, float(settings.llm_temperature), 0.05)
    selected_strategy = st.selectbox("Retrieval Strategy", ["hybrid", "dense", "sparse"])
    selected_expansion = st.checkbox("Multi-Query Expansion", value=settings.query_expansion_enabled)


def _render_result_details(query_text: str, result: dict) -> None:
    rel = result.get("reliability", {})
    level = rel.get("assessment", "n/a")
    badge_color = {"high": "#238636", "medium": "#d29922", "low": "#f85149", "insufficient": "#6e7681"}.get(level, "#4c9aff")
    st.markdown(
        f'<span style="background:{badge_color};color:#fff;padding:2px 8px;border-radius:10px;font-size:12px;">'
        f"Reliability ({rel.get('score_type', 'heuristic')}): {level.upper()} ({rel.get('score', 0.0)})</span> "
        f"&nbsp; Route: <code>{result['route']}</code> &nbsp;|&nbsp; Latency: <code>{result['latency_ms']} ms</code> "
        f"&nbsp;|&nbsp; Trace: <code>{result['trace_id'][:12]}</code>",
        unsafe_allow_html=True,
    )
    if result.get("invalid_citations"):
        st.warning(f"Flagged unverified citation markers: {result['invalid_citations']}")
    if result.get("citations"):
        with st.expander(f"Verified Citations ({len(result['citations'])})", expanded=True):
            for cite in result["citations"]:
                page_str = f" (p.{cite['page']})" if cite.get("page") is not None else ""
                st.markdown(f"**[{cite['citation_id']}] {cite['source']}{page_str}**")
                if cite.get("modality") == "image" and cite.get("image_path") and Path(cite["image_path"]).is_file():
                    st.image(cite["image_path"], width=420)
                highlighted = highlight_evidence_html(query_text, cite["evidence"])
                st.markdown(f'<div style="font-size:13px;line-height:1.5;opacity:0.9;">{highlighted}</div>', unsafe_allow_html=True)
    elif result.get("sources"):
        with st.expander(f"Retrieved Context Pool ({len(result['sources'])})"):
            for src in result["sources"]:
                st.markdown(f"**{src['metadata'].get('source', 'unknown')}**")
                st.markdown(highlight_evidence_html(query_text, src["chunk"][:250]), unsafe_allow_html=True)

    if result.get("stages"):
        with st.expander("Stage Latency Waterfall"):
            st.altair_chart(build_stage_latency_chart(result["stages"]), use_container_width=True)


if page == "RAG Chat & Citations":
    st.header("RAG Chat & Verifiable Citations")
    col_cfg1, col_cfg2, col_cfg3 = st.columns([2, 1, 1])
    use_conv = col_cfg1.toggle("Conversational Session Memory", value=False)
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

        with st.chat_message("assistant"):
            if use_conv:
                with st.spinner("Thinking with conversation memory..."):
                    result = chat_with_rag(
                        question,
                        session_id=st.session_state.session_id,
                        top_k=top_k,
                        model_name=selected_model,
                        temperature=selected_temp,
                        retrieval_strategy=selected_strategy,
                    )
                st.write(result["answer"])
            else:
                status_box = st.status("Running RAG pipeline...", expanded=False)
                result_holder: dict = {}

                def _token_gen():
                    for event in stream_ask_question(
                        question,
                        top_k=top_k,
                        model_name=selected_model,
                        temperature=selected_temp,
                        retrieval_strategy=selected_strategy,
                        query_expansion=selected_expansion,
                    ):
                        if event["type"] == "stage":
                            status_box.update(label=f"Stage: {event['stage']}...")
                        elif event["type"] == "token":
                            yield event["token"]
                        elif event["type"] == "done":
                            result_holder["result"] = event["result"]

                st.write_stream(_token_gen())
                status_box.update(label="Pipeline complete", state="complete")
                result = result_holder["result"]

            st.session_state.recent_traces.insert(0, result)
            _render_result_details(question, result)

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
                    st.markdown(highlight_evidence_html(q, r["chunk"][:180]), unsafe_allow_html=True)

elif page == "Enterprise Ontology & Graph":
    st.header("Enterprise Ontology & Knowledge Graph")
    kg = OntologyGraphStore()
    stats = kg.get_stats()
    c1, c2, c3 = st.columns(3)
    c1.metric("Ontology Version", stats["ontology_version"])
    c2.metric("Canonical Entities", stats["entities"])
    c3.metric("Knowledge Triples", stats["triples"])

    with st.expander("Ontology Schema (Entity Types, Relations & Aliases)"):
        st.write("**Entity Types:**", kg.schema.entity_types)
        st.write("**Relation Types:**", kg.schema.relation_types)
        st.json(kg.schema.aliases)

    entity_query = st.text_input("Traverse Entity Neighborhood (1–2 Hops)", "Extreme Programming")
    hops = st.slider("Max Hops", 1, 2, 2)
    if st.button("Explore Graph", type="primary"):
        edges = kg.neighbors(entity_query, max_hops=hops)
        if edges:
            st.dataframe(edges, use_container_width=True)
        else:
            st.info("No graph edges found for this entity yet. Run Incremental Sync / Rebuild to extract triples.")

    st.subheader("Recent Knowledge Graph Triples")
    triples = kg.list_triples(limit=50)
    if triples:
        st.dataframe(triples, use_container_width=True)
    else:
        st.info("Knowledge graph is empty. Run indexing to populate ontology triples.")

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

    exps = ExperimentTracker().list_experiments()
    if exps:
        st.subheader("Experiment Comparison")
        st.altair_chart(build_experiment_comparison_chart(exps), use_container_width=True)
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
                st.altair_chart(build_stage_latency_chart(tr["stages"]), use_container_width=True)
                st.dataframe(tr["stages"], use_container_width=True)
    else:
        st.info("Submit a query in RAG Chat to inspect live request stage traces.")

elif page == "Interactive Learning Lab":
    render_learning_lab()
