"""Small shared UI helpers so every page explains things the same way."""

from __future__ import annotations

import streamlit as st


def plain_english(text: str, *, analogy: str | None = None) -> None:
    """One-paragraph beginner summary, optionally with an everyday analogy."""
    body = f"**🗣️ In plain English:** {text}"
    if analogy:
        body += f"\n\n**🧩 Analogy:** {analogy}"
    st.info(body)


def key_takeaways(points: list[str]) -> None:
    """Short 'remember this' list shown at the end of a section."""
    st.markdown("#### 📝 Key takeaways")
    st.success("\n".join(f"- {p}" for p in points))


def simulated_note(what: str = "The numbers in this demo") -> None:
    """Make it obvious when a chart/metric is illustrative rather than measured."""
    st.caption(f"ℹ️ {what} are **illustrative**, not measured — they show the *shape* of the trade-off.")
