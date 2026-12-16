"""UI styling, legend chips, and clean card components for the Streamlit app."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from app.inference import CLASS_META


def inject_custom_css() -> None:
    """Apply crisp, understated engineering-dashboard CSS."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.75rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }
        .app-header {
            border-bottom: 1px solid #E2E8F0;
            padding-bottom: 0.85rem;
            margin-bottom: 1.15rem;
        }
        .app-title {
            font-size: 1.65rem;
            font-weight: 700;
            color: #0F172A;
            letter-spacing: -0.02em;
            margin: 0;
        }
        .app-subtitle {
            font-size: 0.92rem;
            color: #475569;
            margin-top: 0.25rem;
        }
        .legend-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.65rem;
            margin: 0.4rem 0 1.0rem 0;
        }
        .class-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 6px;
            padding: 0.28rem 0.65rem;
            font-size: 0.84rem;
            color: #0F172A;
        }
        .chip-dot {
            width: 10px;
            height: 10px;
            border-radius: 2px;
            display: inline-block;
            flex-shrink: 0;
        }
        .summary-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 1rem 1.15rem;
            margin: 0.75rem 0 1rem 0;
        }
        .summary-grid {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
        }
        .summary-stat-label {
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.15rem;
        }
        .summary-stat-value {
            font-size: 1.35rem;
            font-weight: 700;
            color: #0F172A;
        }
        .notice-card {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-left: 4px solid #0F766E;
            border-radius: 6px;
            padding: 1rem 1.15rem;
            margin: 0.75rem 0;
            color: #1E293B;
        }
        .limit-card {
            background: #FFFBEB;
            border: 1px solid #FDE68A;
            border-left: 4px solid #D97706;
            border-radius: 6px;
            padding: 1rem 1.15rem;
            margin: 0.75rem 0;
            color: #1E293B;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    st.markdown(
        """
        <div class="app-header">
            <div class="app-title">Road Damage &amp; Pothole Detection System</div>
            <div class="app-subtitle">
                Automated pavement distress inspection for longitudinal cracks (D00),
                transverse cracks (D10), alligator cracks (D20), and potholes (D40).
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_class_legend() -> None:
    chips = []
    for code, meta in CLASS_META.items():
        chips.append(
            f'<span class="class-chip">'
            f'<span class="chip-dot" style="background:{meta["hex"]};"></span>'
            f'<strong>{code}</strong>&nbsp;{meta["name"]}'
            f"</span>"
        )
    st.markdown(f'<div class="legend-row">{"".join(chips)}</div>', unsafe_allow_html=True)


def render_summary_card(summary: dict[str, Any]) -> None:
    counts = summary["counts"]
    top = summary["top_detection"]
    top_str = (
        f"{top['class_code']} ({top['confidence']:.2f})"
        if top is not None
        else "None"
    )

    chips_html = "".join(
        f'<span class="class-chip">'
        f'<span class="chip-dot" style="background:{CLASS_META[c]["hex"]};"></span>'
        f'<strong>{c}</strong>: {counts[c]}'
        f"</span>"
        for c in CLASS_META
    )

    st.markdown(
        f"""
        <div class="summary-card">
            <div class="summary-grid">
                <div>
                    <div class="summary-stat-label">Total Detections</div>
                    <div class="summary-stat-value">{summary['total']}</div>
                </div>
                <div>
                    <div class="summary-stat-label">Highest Confidence</div>
                    <div class="summary-stat-value" style="font-size:1.1rem;">{top_str}</div>
                </div>
                <div style="display:flex; flex-wrap:wrap; gap:0.45rem;">
                    {chips_html}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_missing_weights_card(weights_path: Path) -> None:
    st.markdown(
        f"""
        <div class="notice-card">
            <strong>Model weights not found at <code>{weights_path.as_posix()}</code></strong>
            <p style="margin:0.4rem 0 0.25rem 0;">
                Copy your trained YOLOv8s weights file (e.g. <code>best.pt</code> from Colab) to:
            </p>
            <code>{weights_path.as_posix()}</code>
            <p style="margin:0.45rem 0 0 0; font-size:0.88rem; color:#475569;">
                Once the file is in place, reload this page to run detection.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
