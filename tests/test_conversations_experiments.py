"""Unit tests for conversational RAG and experiment tracking."""

from app.conversations import ConversationStore, chat_with_rag, reformulate_query
from app.experiments import ExperimentTracker


def test_conversation_store_session_isolation_and_deletion(tmp_path):
    store = ConversationStore(tmp_path / "conv.sqlite")
    s1 = store.create_session("sess_1")
    s2 = store.create_session("sess_2")

    store.append_message(s1, "user", "What is XP?")
    store.append_message(s1, "assistant", "Extreme Programming.")
    store.append_message(s2, "user", "What is Scrum?")

    assert len(store.get_history(s1)) == 2
    assert len(store.get_history(s2)) == 1

    store.delete_session(s1)
    assert store.get_history(s1) == []
    assert len(store.get_history(s2)) == 1


def test_reformulate_query_with_and_without_history():
    assert reformulate_query("What is XP?", []) == "What is XP?"
    history = [{"role": "user", "content": "Tell me about XP"}, {"role": "assistant", "content": "XP is agile."}]
    rewritten = reformulate_query("What are its values?", history, llm_fn=lambda p: "What are XP's values?")
    assert rewritten == "What are XP's values?"


def test_chat_with_rag_persists_turns(monkeypatch, tmp_path):
    store = ConversationStore(tmp_path / "conv.sqlite")
    monkeypatch.setattr(
        "app.conversations.ask_question",
        lambda q, top_k=None, **kw: {
            "request_id": "req1",
            "trace_id": "trace1",
            "answer": "XP is agile [1].",
            "sources": [],
            "citations": [],
            "route": "DOCUMENT",
            "latency_ms": 12.0,
            "stages": [],
        },
    )

    res = chat_with_rag("What is XP?", session_id="s1", store=store)
    assert res["session_id"] == "s1"
    assert res["standalone_query"] == "What is XP?"
    hist = store.get_history("s1")
    assert len(hist) == 2
    assert hist[0]["content"] == "What is XP?"
    assert hist[1]["content"] == "XP is agile [1]."


def test_experiment_tracker_logs_and_lists_experiments(tmp_path):
    tracker = ExperimentTracker(tmp_path / "exp.sqlite")
    saved = tracker.log_experiment(
        name="hybrid_baseline",
        dataset_id="bcs506_sepm",
        dataset_version="1.0.0",
        config={"strategy": "hybrid", "top_k": 3},
        metrics={"precision_at_k": 1.0, "mrr": 1.0},
    )
    assert saved["name"] == "hybrid_baseline"
    listed = tracker.list_experiments()
    assert len(listed) == 1
    assert listed[0]["metrics"]["precision_at_k"] == 1.0
