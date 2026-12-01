"""Altair visualizations, 2D SVD embedding projection, and evidence highlighting."""

import html
import re
from typing import Any

import altair as alt
import numpy as np
import pandas as pd

_STOPWORDS = frozenset(
    {"the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to", "for", "of", "and", "or", "what", "how", "why", "who", "which", "this", "that", "with", "as", "by"}
)


def compute_2d_projection_df(
    embeddings: list[Any],
    labels: list[str],
    previews: list[str],
) -> pd.DataFrame:
    """Project high-dimensional embeddings into 2D via centered SVD."""
    if not embeddings or len(embeddings) < 2:
        return pd.DataFrame(columns=["x", "y", "label", "preview"])

    mat = np.asarray(embeddings, dtype=np.float64)
    centered = mat - mat.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(centered, full_matrices=False)
    coords = u[:, :2] * s[:2]
    if coords.shape[1] == 1:
        coords = np.hstack([coords, np.zeros((coords.shape[0], 1))])

    return pd.DataFrame(
        {
            "x": coords[:, 0],
            "y": coords[:, 1],
            "label": labels,
            "preview": previews,
        }
    )


def build_embedding_scatter_chart(df: pd.DataFrame) -> alt.Chart:
    """Build an interactive Altair scatter plot for 2D projected embeddings."""
    return (
        alt.Chart(df)
        .mark_circle(size=140, opacity=0.88)
        .encode(
            x=alt.X("x:Q", title="Principal Component 1"),
            y=alt.Y("y:Q", title="Principal Component 2"),
            color=alt.Color("label:N", title="Role"),
            tooltip=["label:N", "preview:N"],
        )
        .properties(height=340, title="2D SVD Embedding Space Projection")
        .interactive()
    )


def build_stage_latency_chart(stages: list[dict[str, Any]]) -> alt.Chart:
    """Build a horizontal bar chart of pipeline stage durations."""
    df = pd.DataFrame(stages)
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("duration_ms:Q", title="Duration (ms)"),
            y=alt.Y("stage:N", sort="-x", title="Pipeline Stage"),
            color=alt.Color("status:N", scale=alt.Scale(domain=["ok", "error"], range=["#4c9aff", "#f85149"])),
            tooltip=["stage:N", "duration_ms:Q", "status:N"],
        )
        .properties(height=260, title="Request Stage Latency Breakdown")
    )


def build_experiment_comparison_chart(experiments: list[dict[str, Any]]) -> alt.Chart:
    """Build a grouped bar chart comparing retrieval quality metrics across experiments."""
    rows: list[dict[str, Any]] = []
    for exp in experiments:
        name = exp.get("name", exp.get("experiment_id", "exp"))
        metrics = exp.get("metrics") or {}
        for metric_key in ("precision_at_k", "recall_at_k", "ndcg_at_k", "evidence_hit_rate"):
            if metric_key in metrics:
                rows.append({"experiment": name, "metric": metric_key, "value": float(metrics[metric_key])})

    df = pd.DataFrame(rows)
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("metric:N", title="Metric"),
            y=alt.Y("value:Q", scale=alt.Scale(domain=[0, 1]), title="Score"),
            color=alt.Color("experiment:N", title="Experiment"),
            xOffset="experiment:N",
            tooltip=["experiment:N", "metric:N", "value:Q"],
        )
        .properties(height=300, title="Experiment Quality Comparison")
    )


def highlight_evidence_html(query: str, chunk_text: str) -> str:
    """Safely HTML-escape chunk_text and highlight overlapping query keywords."""
    escaped = html.escape(chunk_text)
    terms = sorted(
        {t for t in re.findall(r"[a-zA-Z0-9]{3,}", query.lower()) if t not in _STOPWORDS},
        key=len,
        reverse=True,
    )
    if not terms:
        return escaped

    pattern = re.compile(r"\b(" + "|".join(re.escape(t) for t in terms) + r")\b", re.IGNORECASE)
    return pattern.sub(
        r'<mark style="background:#264f78;color:#ffffff;padding:1px 3px;border-radius:3px;">\1</mark>',
        escaped,
    )
