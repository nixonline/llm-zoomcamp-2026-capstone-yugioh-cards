from __future__ import annotations

import time
import uuid

import streamlit as st

from card_search import cards_rag, get_cards_by_ids
from observability import get_summary, load_feedback_df, load_interactions_df, log_feedback, log_interaction


st.set_page_config(
    page_title="Yu-Gi-Oh! Card Chat",
    page_icon="🃏",
    layout="wide",
)


st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(circle at top left, rgba(255, 214, 102, 0.18), transparent 28%),
            radial-gradient(circle at top right, rgba(59, 130, 246, 0.14), transparent 24%),
            linear-gradient(180deg, #0f172a 0%, #111827 100%);
        color: #e5e7eb;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .hero {
        padding: 1.1rem 1.2rem;
        border-radius: 1rem;
        background: rgba(17, 24, 39, 0.72);
        border: 1px solid rgba(255, 255, 255, 0.08);
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_card_card(card: dict, rationale: str | None = None) -> None:
    image_url = card.get("image_url_small") or card.get("image_url")
    with st.container(border=True):
        cols = st.columns([1, 1.25])
        with cols[0]:
            if image_url:
                st.image(image_url, use_container_width=True)
            else:
                st.info("No image available.")
        with cols[1]:
            st.markdown(f"**{card.get('name', 'Unknown card')}**")
            st.caption(
                f"{card.get('type', '')} · ATK {card.get('atk', '?')} / DEF {card.get('def', '?')} · "
                f"Level {card.get('level', '?')}"
            )
            st.caption(
                f"{card.get('race', '')} · {card.get('attribute', '')} · {card.get('archetype') or 'No archetype'}"
            )
            st.write(card.get("desc") or "No description available.")
            if rationale:
                st.markdown(f"**Why it fits:** {rationale}")


def render_assistant_payload(payload: dict, message_index: int | None = None) -> None:
    st.markdown(payload["answer"])

    grouped_results = payload.get("grouped_results", [])
    if grouped_results:
        st.markdown("### Aggregate results")
        for row in grouped_results:
            st.write(f"{row['value']}: {row['count']:,}")

    selected_cards = payload.get("selected_cards", [])
    if selected_cards:
        card_ids = [item["card_id"] for item in selected_cards]
        cards = get_cards_by_ids(card_ids)
        cards_by_id = {card["id"]: card for card in cards}

        st.markdown("### Selected cards")
        for selected in selected_cards:
            card = cards_by_id.get(selected["card_id"])
            if card:
                render_card_card(card, selected.get("rationale"))

    with st.expander("Search details", expanded=False):
        st.write(f"Retrieval strategy: {payload.get('retrieval_strategy', 'unknown')}")
        st.write(f"Filters used: {payload.get('filters_used') or {}}")
        st.write(f"FTS used: {payload.get('fts_used') or 'None'}")
        st.write(f"Semantic used: {payload.get('semantic_used') or 'None'}")
        st.write(f"Retrieved card IDs: {payload.get('retrieved_card_ids') or []}")
        st.write(f"Evaluation: {payload.get('evaluation') or 'N/A'}")
        st.write(f"Estimated cost: ${payload.get('estimated_cost', 0.0):.6f}")

    feedback = payload.get("feedback")
    if feedback:
        st.caption(f"Feedback saved: {feedback['rating']}")
        if feedback.get("comment"):
            st.caption(f"Note: {feedback['comment']}")
        return

    if message_index is None or "interaction_id" not in payload:
        return

    with st.form(key=f"feedback_form_{payload['interaction_id']}"):
        rating = st.radio(
            "Was this answer helpful?",
            ["Helpful", "Not helpful"],
            horizontal=True,
            index=0,
            key=f"rating_{payload['interaction_id']}",
        )
        comment = st.text_area(
            "Optional note",
            placeholder="What should we improve?",
            key=f"comment_{payload['interaction_id']}",
        )
        submitted = st.form_submit_button("Save feedback")
        if submitted:
            log_feedback(payload["interaction_id"], rating, comment.strip() or None)
            st.session_state.messages[message_index]["feedback"] = {
                "rating": rating,
                "comment": comment.strip() or None,
            }
            st.success("Feedback saved.")


def render_chat_page() -> None:
    st.markdown(
        """
        <div class="hero">
            <h1 style="margin: 0;">Yu-Gi-Oh! Card Chat</h1>
            <p style="margin: 0.35rem 0 0; color: #cbd5e1;">
                Ask for cards by effect, archetype, stats, or synergy, and the app will show matching cards with images.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for index, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                render_assistant_payload(message["payload"], message_index=index)
            else:
                st.markdown(message["content"])

    prompt = st.chat_input("Provide a description of the Yu-Gi-Oh! card you're looking for!")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching cards and drafting an answer..."):
                started_at = time.perf_counter()
                payload = cards_rag(prompt, result_limit=st.session_state.result_limit)
                duration_seconds = time.perf_counter() - started_at
                payload["interaction_id"] = log_interaction(
                    st.session_state.session_id,
                    prompt,
                    payload,
                    duration_seconds=duration_seconds,
                )
            st.session_state.messages.append({"role": "assistant", "payload": payload})
            render_assistant_payload(payload, message_index=len(st.session_state.messages) - 1)


def _group_by_date(df: pd.DataFrame, value_column: str, freq: str = "D", agg: str = "sum") -> pd.DataFrame:
    import pandas as pd

    if df.empty or "created_at" not in df.columns or value_column not in df.columns:
        return pd.DataFrame()
    temp = df.dropna(subset=["created_at"]).copy()
    if temp.empty:
        return pd.DataFrame()
    temp = temp.set_index("created_at")
    if agg == "mean":
        return temp[[value_column]].resample(freq).mean().fillna(0)
    return temp[[value_column]].resample(freq).sum().fillna(0)


def render_monitoring_page() -> None:
    st.markdown(
        """
        <div class="hero">
            <h1 style="margin: 0;">Monitoring Dashboard</h1>
            <p style="margin: 0.35rem 0 0; color: #cbd5e1;">
                Local observability for chat traffic, latency, cost, and feedback.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    interactions = load_interactions_df(limit=500)
    feedback = load_feedback_df(limit=500)
    summary = get_summary()

    total_duration = interactions["duration_seconds"].dropna().mean() if "duration_seconds" in interactions else 0.0
    avg_cost = interactions["estimated_cost"].dropna().mean() if "estimated_cost" in interactions else 0.0
    helpful_rate = 0.0
    if summary["feedback"]:
        helpful_rate = summary["helpful"] / summary["feedback"]

    metric_cols = st.columns(4)
    metric_cols[0].metric("Interactions", f"{summary['interactions']:,}")
    metric_cols[1].metric("Feedback entries", f"{summary['feedback']:,}")
    metric_cols[2].metric("Avg latency", f"{(total_duration or 0.0):.2f}s")
    metric_cols[3].metric("Helpful rate", f"{helpful_rate:.0%}")

    chart_cols = st.columns(2)
    if not interactions.empty:
        daily_interactions = interactions.dropna(subset=["created_at"]).set_index("created_at").resample("D").size()
        daily_cost = _group_by_date(interactions, "estimated_cost", agg="mean")
        daily_duration = _group_by_date(interactions, "duration_seconds", agg="mean")
        daily_tokens = interactions.dropna(subset=["created_at"]).set_index("created_at")[
            ["planner_input_tokens", "answer_input_tokens", "planner_output_tokens", "answer_output_tokens"]
        ].resample("D").sum().fillna(0)

        with chart_cols[0]:
            st.subheader("Interactions over time")
            st.line_chart(daily_interactions, height=220)
            st.subheader("Average estimated cost")
            st.line_chart(daily_cost, height=220)

        with chart_cols[1]:
            st.subheader("Average latency")
            st.line_chart(daily_duration, height=220)
            st.subheader("Token consumption")
            st.line_chart(daily_tokens, height=220)
    else:
        st.info("No interactions logged yet.")

    more_cols = st.columns(2)
    with more_cols[0]:
        st.subheader("Retrieval strategy mix")
        if not interactions.empty and "retrieval_strategy" in interactions.columns:
            strategy_counts = interactions["retrieval_strategy"].fillna("unknown").value_counts()
            st.bar_chart(strategy_counts)
        else:
            st.info("No retrieval data yet.")

    with more_cols[1]:
        st.subheader("Feedback ratings")
        if not feedback.empty and "rating" in feedback.columns:
            rating_counts = feedback["rating"].fillna("unknown").value_counts()
            st.bar_chart(rating_counts)
        else:
            st.info("No feedback yet.")

    st.subheader("Interaction log")
    if not interactions.empty:
        display_columns = [
            "created_at",
            "question",
            "retrieval_strategy",
            "duration_seconds",
            "estimated_cost",
            "feedback_rating",
            "feedback_comment",
            "retrieved_card_ids",
            "selected_card_ids",
        ]
        existing_columns = [column for column in display_columns if column in interactions.columns]
        table_df = interactions[existing_columns].copy()
        st.dataframe(table_df, use_container_width=True, hide_index=True)
    else:
        st.info("The log table will appear once users start chatting.")


with st.sidebar:
    st.header("Settings")
    st.session_state.mode = st.radio("Mode", ["Chat", "Monitoring"], index=0)
    st.session_state.result_limit = st.slider("Retrieved results", min_value=5, max_value=20, value=10, step=1)
    if st.session_state.mode == "Chat" and st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    summary = get_summary()
    st.divider()
    st.subheader("Monitoring")
    st.write(f"Logged interactions: {summary['interactions']}")
    st.write(f"Feedback entries: {summary['feedback']}")
    st.write(f"Helpful: {summary['helpful']}")
    st.write(f"Not helpful: {summary['not_helpful']}")

    st.divider()
    st.caption("Built on the existing hybrid search + answer pipeline.")
    st.caption("This is my capstone project for LLM Zoomcamp 2026")
    st.caption("NS | [GitHub](https://github.com/nixonline/llm-zoomcamp-2026-capstone-yugioh-cards)")


if st.session_state.mode == "Monitoring":
    render_monitoring_page()
else:
    render_chat_page()
