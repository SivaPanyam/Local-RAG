"""Unit tests for prompt construction."""

from app.prompt import build_prompt


def test_build_prompt_includes_sources_and_abstention_rule():
    retrieved = [
        {"chunk": "XP emphasizes continual testing.", "metadata": {"source": "mod3.pdf"}, "distance": 0.3},
        {"chunk": "Scrum uses sprints.", "metadata": {"source": "mod3.pdf"}, "distance": 0.5},
    ]
    prompt = build_prompt("What does XP emphasize?", retrieved)

    assert "[Source 1: mod3.pdf]" in prompt
    assert "[Source 2: mod3.pdf]" in prompt
    assert "XP emphasizes continual testing." in prompt
    assert "I don't have enough information in the provided documents." in prompt
    assert "What does XP emphasize?" in prompt
