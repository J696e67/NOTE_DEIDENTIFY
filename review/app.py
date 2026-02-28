"""Streamlit QA review interface for low-confidence PHI detections.

Launch with: streamlit run review/app.py
"""

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="PHI De-identification QA Review", layout="wide")

# --- State Initialization ---
if "review_decisions" not in st.session_state:
    st.session_state.review_decisions = {}
if "reviewer_id" not in st.session_state:
    st.session_state.reviewer_id = ""


def load_batch_output(uploaded_file) -> pd.DataFrame:
    """Load and parse the batch output CSV."""
    df = pd.read_csv(uploaded_file)
    # Parse findings JSON
    df["findings"] = df["findings_json"].apply(
        lambda x: json.loads(x) if pd.notna(x) and x else []
    )
    return df


def get_context(text: str, start: int, end: int, window: int = 50) -> tuple[str, str, str]:
    """Get surrounding context for a finding."""
    ctx_start = max(0, start - window)
    ctx_end = min(len(text), end + window)
    before = text[ctx_start:start]
    span = text[start:end]
    after = text[end:ctx_end]
    return before, span, after


def main():
    st.title("PHI De-identification QA Review")

    # Sidebar: config
    with st.sidebar:
        st.header("Settings")
        st.session_state.reviewer_id = st.text_input(
            "Reviewer ID", value=st.session_state.reviewer_id
        )
        confidence_threshold = st.slider(
            "Show findings below confidence", 0.0, 1.0, 0.7, 0.05
        )
        uploaded_file = st.file_uploader("Upload batch output CSV", type=["csv"])

    if not uploaded_file:
        st.info("Upload a batch output CSV from the de-identification pipeline to begin review.")
        return

    if not st.session_state.reviewer_id:
        st.warning("Please enter your Reviewer ID in the sidebar.")
        return

    # Load data
    df = load_batch_output(uploaded_file)

    # --- Summary Dashboard ---
    st.header("Summary Dashboard")
    total_notes = len(df)
    total_findings = df["findings"].apply(len).sum()
    low_confidence_count = sum(
        1 for _, row in df.iterrows()
        for f in row["findings"]
        if f.get("confidence", 1.0) < confidence_threshold
    )
    notes_needing_review = sum(
        1 for _, row in df.iterrows()
        if any(f.get("confidence", 1.0) < confidence_threshold for f in row["findings"])
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Notes", total_notes)
    col2.metric("Total Findings", total_findings)
    col3.metric("Low-Confidence Findings", low_confidence_count)
    col4.metric("Notes Needing Review", notes_needing_review)

    # Category breakdown
    category_counts = {}
    for _, row in df.iterrows():
        for f in row["findings"]:
            cat = f.get("category", "UNKNOWN")
            category_counts[cat] = category_counts.get(cat, 0) + 1

    if category_counts:
        st.subheader("Findings by Category")
        cat_df = pd.DataFrame(
            sorted(category_counts.items(), key=lambda x: -x[1]),
            columns=["Category", "Count"],
        )
        st.bar_chart(cat_df.set_index("Category"))

    # --- Review Queue ---
    st.header("Review Queue")
    st.write(f"Showing findings with confidence < {confidence_threshold}")

    review_items = []
    for _, row in df.iterrows():
        for i, f in enumerate(row["findings"]):
            if f.get("confidence", 1.0) < confidence_threshold:
                review_items.append({
                    "note_id": row["note_id"],
                    "finding_index": i,
                    "finding": f,
                    "original_text": row["original_text"],
                })

    if not review_items:
        st.success("No findings below the confidence threshold. All clear!")
        return

    for idx, item in enumerate(review_items):
        f = item["finding"]
        note_id = item["note_id"]
        before, span, after = get_context(
            item["original_text"],
            f.get("start", 0),
            f.get("end", 0),
        )

        with st.expander(
            f"Note {note_id} — [{f['category']}] \"{span}\" "
            f"(confidence: {f.get('confidence', 0):.2f}, stage: {f.get('stage', '?')})",
            expanded=idx < 5,
        ):
            # Show context with highlighted span
            st.markdown(
                f"...{before}**:red[{span}]**{after}...",
                unsafe_allow_html=False,
            )

            st.caption(f"Reasoning: {f.get('reasoning', 'N/A')}")

            # Review actions
            key = f"{note_id}_{item['finding_index']}"
            col_a, col_b, col_c = st.columns(3)

            with col_a:
                if st.button("Approve", key=f"approve_{key}"):
                    st.session_state.review_decisions[key] = {
                        "note_id": note_id,
                        "finding_index": item["finding_index"],
                        "action": "approve",
                        "reviewer_id": st.session_state.reviewer_id,
                        "timestamp": datetime.now().isoformat(),
                    }
                    st.success("Approved")

            with col_b:
                if st.button("Reject", key=f"reject_{key}"):
                    st.session_state.review_decisions[key] = {
                        "note_id": note_id,
                        "finding_index": item["finding_index"],
                        "action": "reject",
                        "reviewer_id": st.session_state.reviewer_id,
                        "timestamp": datetime.now().isoformat(),
                    }
                    st.info("Rejected — original text will be kept")

            with col_c:
                categories = [
                    "NAME", "ADDRESS", "DATE", "PHONE", "FAX", "EMAIL",
                    "SSN", "MRN", "HEALTHPLAN_ID", "ACCOUNT", "LICENSE",
                    "VEHICLE_ID", "DEVICE_ID", "URL", "IP", "BIOMETRIC",
                    "PHOTO", "OTHER_ID",
                ]
                new_cat = st.selectbox(
                    "Re-categorize",
                    categories,
                    index=categories.index(f["category"]) if f["category"] in categories else 0,
                    key=f"recat_{key}",
                )
                if st.button("Apply", key=f"recat_apply_{key}"):
                    st.session_state.review_decisions[key] = {
                        "note_id": note_id,
                        "finding_index": item["finding_index"],
                        "action": "recategorize",
                        "new_category": new_cat,
                        "reviewer_id": st.session_state.reviewer_id,
                        "timestamp": datetime.now().isoformat(),
                    }
                    st.success(f"Re-categorized to {new_cat}")

    # Export decisions
    st.header("Export Decisions")
    if st.session_state.review_decisions:
        decisions_df = pd.DataFrame(st.session_state.review_decisions.values())
        st.dataframe(decisions_df)

        csv_data = decisions_df.to_csv(index=False)
        st.download_button(
            "Download Review Decisions CSV",
            csv_data,
            file_name=f"review_decisions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
        )
    else:
        st.info("No review decisions recorded yet.")


if __name__ == "__main__":
    main()
