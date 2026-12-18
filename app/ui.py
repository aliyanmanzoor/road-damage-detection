"""UI styling, legend chips, and clean card components for the Streamlit app."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from app.inference import CLASS_META, MODEL_NAME


def inject_custom_css() -> None:
    """Apply calm, high-contrast road-inspection dashboard styling."""
    st.markdown(
        """
        <style>
        html, body, [class*="css"] {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            font-size: 15px;
            color: #1B2430;
            font-variant-numeric: tabular-nums;
        }
        .stApp {
            background-color: #FAF8F5;
        }
        .block-container {
            padding-top: 3.75rem !important;
            padding-bottom: 3rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
            max-width: 1100px !important;
            margin: 0 auto;
        }
        /* Accessible focus outlines */
        button:focus-visible, input:focus-visible, select:focus-visible, [tabindex]:focus-visible {
            outline: 2px solid #0F766E !important;
            outline-offset: 2px !important;
        }
        /* Header */
        .app-header {
            display: flex;
            align-items: flex-end;
            justify-content: space-between;
            gap: 1rem;
            border-bottom: 1px solid #E4E0D8;
            padding-bottom: 16px;
            margin-bottom: 20px;
        }
        .app-title {
            font-size: 1.65rem;
            font-weight: 600;
            color: #1B2430;
            letter-spacing: -0.02em;
            line-height: 1.25;
            margin: 0;
        }
        .app-subtitle {
            font-size: 15px;
            color: #475569;
            margin-top: 6px;
            line-height: 1.45;
        }
        .model-tag {
            font-size: 13px;
            color: #475569;
            white-space: nowrap;
            padding-bottom: 2px;
        }
        /* Sidebar */
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E4E0D8;
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 2.5rem !important;
            padding-left: 1.25rem !important;
            padding-right: 1.25rem !important;
        }
        .sidebar-group-label {
            font-size: 12px;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #475569;
            margin: 16px 0 8px 0;
        }
        .sidebar-helper {
            font-size: 13px;
            color: #52606D;
            margin: -6px 0 12px 0;
            line-height: 1.35;
        }
        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 24px;
            border-bottom: 1px solid #E4E0D8;
            margin-bottom: 16px;
        }
        .stTabs [data-baseweb="tab"] {
            font-size: 15px;
            font-weight: 600;
            color: #475569;
            padding: 8px 2px 10px 2px;
            border-radius: 0;
        }
        .stTabs [aria-selected="true"] {
            color: #0F766E !important;
        }
        /* Legend & class chips */
        .legend-row {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin: 8px 0 16px 0;
        }
        .class-chip {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            background: #FFFFFF;
            border: 1px solid #E4E0D8;
            border-radius: 6px;
            padding: 6px 10px;
            font-size: 13px;
            color: #1B2430;
        }
        .chip-dot {
            width: 10px;
            height: 10px;
            border-radius: 2px;
            display: inline-block;
            flex-shrink: 0;
        }
        .mono-code {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 13px;
        }
        /* File uploader dropzone card */
        [data-testid="stFileUploaderDropzone"] {
            background-color: #FFFFFF !important;
            border: 1.5px dashed #94A3B8 !important;
            border-radius: 6px !important;
            padding: 24px 20px !important;
        }
        [data-testid="stFileUploaderDropzone"] button {
            background-color: #0F766E !important;
            color: #FFFFFF !important;
            border: 1px solid #0F766E !important;
            border-radius: 6px !important;
            font-weight: 600 !important;
            font-size: 14px !important;
            padding: 6px 16px !important;
        }
        [data-testid="stFileUploaderDropzone"] button:hover {
            background-color: #0D5E58 !important;
        }
        .dropzone-intro {
            background: #FFFFFF;
            border: 1px solid #E4E0D8;
            border-radius: 6px;
            padding: 20px;
            margin-bottom: 12px;
            text-align: center;
        }
        .dropzone-title {
            font-size: 16px;
            font-weight: 600;
            color: #1B2430;
            margin: 0 0 4px 0;
        }
        .dropzone-hint {
            font-size: 13px;
            color: #475569;
            margin: 0;
        }
        /* Summary strip */
        .summary-card {
            background: #FFFFFF;
            border: 1px solid #E4E0D8;
            border-radius: 6px;
            padding: 20px;
            margin: 16px 0;
        }
        .summary-grid {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 16px;
        }
        .summary-stat-label {
            font-size: 13px;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #475569;
            margin-bottom: 4px;
        }
        .summary-stat-value {
            font-size: 22px;
            font-weight: 600;
            color: #1B2430;
            font-variant-numeric: tabular-nums;
        }
        /* Notice & limitations cards */
        .notice-card {
            background: #FFFFFF;
            border: 1px solid #E4E0D8;
            border-left: 4px solid #0F766E;
            border-radius: 6px;
            padding: 20px;
            margin: 16px 0;
            color: #1B2430;
        }
        .limit-card {
            background: #FFFDF7;
            border: 1px solid #E4E0D8;
            border-left: 4px solid #D97706;
            border-radius: 6px;
            padding: 20px;
            margin: 16px 0;
            color: #1B2430;
        }
        /* Secondary style for download buttons & regular buttons */
        .stDownloadButton button, .stButton button {
            border-radius: 6px !important;
            border: 1px solid #CBD5E1 !important;
            background-color: #FFFFFF !important;
            color: #1B2430 !important;
            font-size: 14px !important;
            font-weight: 500 !important;
            padding: 6px 14px !important;
        }
        .stDownloadButton button:hover, .stButton button:hover {
            border-color: #0F766E !important;
            color: #0F766E !important;
        }
        /* Minimum 13px captions */
        [data-testid="stCaptionContainer"], .stCaption {
            font-size: 13px !important;
            color: #475569 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    st.markdown(
        f"""
        <div class="app-header">
            <div>
                <h1 class="app-title">Road Damage &amp; Pothole Detection System</h1>
                <div class="app-subtitle">
                    Inspect road photographs for longitudinal, transverse, and alligator cracks or potholes.
                </div>
            </div>
            <div class="model-tag">{MODEL_NAME} &middot; CPU</div>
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
            f'<span class="mono-code"><strong>{code}</strong></span>&nbsp;{meta["name"]}'
            f"</span>"
        )
    st.markdown(f'<div class="legend-row">{"".join(chips)}</div>', unsafe_allow_html=True)


def render_summary_card(summary: dict[str, Any]) -> None:
    counts = summary["counts"]
    top = summary["top_detection"]
    top_str = (
        f'<span class="mono-code">{top["class_code"]}</span> ({top["confidence"]:.2f})'
        if top is not None
        else "None"
    )

    chips_html = "".join(
        f'<span class="class-chip">'
        f'<span class="chip-dot" style="background:{CLASS_META[c]["hex"]};"></span>'
        f'<span class="mono-code"><strong>{c}</strong></span>: {counts[c]}'
        f"</span>"
        for c in CLASS_META
    )

    st.markdown(
        f"""
        <div class="summary-card">
            <div class="summary-grid">
                <div>
                    <div class="summary-stat-label">Total detections</div>
                    <div class="summary-stat-value">{summary['total']}</div>
                </div>
                <div>
                    <div class="summary-stat-label">Highest confidence</div>
                    <div class="summary-stat-value" style="font-size:18px;">{top_str}</div>
                </div>
                <div style="display:flex; flex-wrap:wrap; gap:8px;">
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
            <strong>Model weights not found at <span class="mono-code">{weights_path.as_posix()}</span></strong>
            <p style="margin:8px 0 6px 0;">
                Copy your trained YOLOv8s weights file (e.g. <span class="mono-code">best.pt</span> from Colab) to:
            </p>
            <div class="mono-code" style="background:#FAF8F5; padding:8px 12px; border:1px solid #E4E0D8; border-radius:6px; display:inline-block;">
                {weights_path.as_posix()}
            </div>
            <p style="margin:8px 0 0 0; font-size:13px; color:#475569;">
                Once the file is in place, reload this page to run detection.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
