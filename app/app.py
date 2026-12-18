"""Streamlit web application for Road Damage & Pothole Detection."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import pandas as pd
import streamlit as st

from app.inference import (
    ALL_CLASS_CODES,
    CLASS_META,
    DEFAULT_WEIGHTS_PATH,
    MODEL_IMAGE_SIZE,
    MODEL_NAME,
    annotate_image,
    cap_image_size,
    decode_uploaded_bytes,
    encode_png_bytes,
    load_yolo_model,
    run_inference,
    summarize_detections,
)
from app.ui import (
    inject_custom_css,
    render_class_legend,
    render_header,
    render_missing_weights_card,
    render_summary_card,
)

SAMPLES_DIR = PROJECT_ROOT / "app" / "assets" / "samples"
RESULTS_METRICS_CSV = PROJECT_ROOT / "results" / "metrics" / "comparison.csv"
PLOTS_DIR = PROJECT_ROOT / "results" / "plots"
SAMPLE_EXTS = {".jpg", ".jpeg", ".png"}


def _list_sample_images() -> list[Path]:
    if not SAMPLES_DIR.exists():
        return []
    return sorted(p for p in SAMPLES_DIR.iterdir() if p.suffix.lower() in SAMPLE_EXTS)


def _style_comparison_table(df: pd.DataFrame):
    """Bold the best value in each numeric metric column with a light teal tint."""
    lower_is_better: set[str] = set()
    numeric_cols = [
        c for c in df.columns
        if c not in ("model", "split") and pd.api.types.is_numeric_dtype(df[c])
    ]

    def _highlight_best(col: pd.Series) -> list[str]:
        if col.name not in numeric_cols or col.dropna().empty:
            return [""] * len(col)
        target = col.min() if col.name in lower_is_better else col.max()
        return [
            "font-weight: 700; background-color: #E6F4F1; color: #0F514C;"
            if pd.notna(v) and v == target
            else ""
            for v in col
        ]

    styler = df.style.apply(_highlight_best, axis=0)
    fmt = {c: "{:.4f}" for c in numeric_cols}
    if "FPS" in fmt:
        fmt["FPS"] = "{:.1f}"
    return styler.format(fmt, na_rep="-")


def _process_and_display_image(
    name: str,
    raw_bytes: bytes,
    model,
    conf_thresh: float,
    nms_thresh: float,
    selected_classes: list[str],
    show_labels: bool,
    key_prefix: str,
) -> None:
    bgr = decode_uploaded_bytes(raw_bytes)
    if bgr is None:
        st.error(f"Could not decode '{name}'. Please upload a valid JPG or PNG image.")
        return

    bgr_capped = cap_image_size(bgr, max_side=1280)
    detections = run_inference(
        model=model,
        bgr_img=bgr_capped,
        conf_threshold=conf_thresh,
        nms_threshold=nms_thresh,
        selected_classes=selected_classes,
    )
    annotated_bgr = annotate_image(bgr_capped, detections, show_labels=show_labels)
    summary = summarize_detections(detections)

    col_orig, col_pred = st.columns(2, gap="medium")
    with col_orig:
        st.caption(f"Original — {name} ({bgr_capped.shape[1]}×{bgr_capped.shape[0]})")
        st.image(cv2.cvtColor(bgr_capped, cv2.COLOR_BGR2RGB), use_container_width=True)
    with col_pred:
        st.caption(f"Detected — {summary['total']} region(s)")
        st.image(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

    render_summary_card(summary)

    if summary["total"] == 0:
        st.info("No road damage detected above the current confidence threshold.")
    else:
        st.dataframe(summary["df"], use_container_width=True, hide_index=True)

    _, dl_col1, dl_col2 = st.columns([3, 1, 1])
    stem = Path(name).stem
    with dl_col1:
        st.download_button(
            label="Download PNG",
            data=encode_png_bytes(annotated_bgr),
            file_name=f"{stem}_detected.png",
            mime="image/png",
            key=f"{key_prefix}_png",
            use_container_width=True,
        )
    with dl_col2:
        st.download_button(
            label="Download CSV",
            data=summary["df"].to_csv(index=False).encode("utf-8"),
            file_name=f"{stem}_detections.csv",
            mime="text/csv",
            key=f"{key_prefix}_csv",
            use_container_width=True,
        )


def main() -> None:
    st.set_page_config(
        page_title="Road Damage & Pothole Detection",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()
    render_header()

    # ── Sidebar controls ─────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown('<div class="sidebar-group-label">Detection</div>', unsafe_allow_html=True)
        conf_thresh = st.slider(
            "Confidence threshold", min_value=0.05, max_value=0.95, value=0.25, step=0.05
        )
        st.markdown(
            '<div class="sidebar-helper">Minimum score required to show a box.</div>',
            unsafe_allow_html=True,
        )
        nms_thresh = st.slider(
            "NMS IoU threshold", min_value=0.10, max_value=0.90, value=0.45, step=0.05
        )
        st.markdown(
            '<div class="sidebar-helper">Lower values merge overlapping boxes more strictly.</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sidebar-group-label">Display</div>', unsafe_allow_html=True)
        selected_classes = st.multiselect(
            "Visible damage classes",
            options=ALL_CLASS_CODES,
            default=ALL_CLASS_CODES,
            format_func=lambda c: f"{c} — {CLASS_META[c]['name']}",
        )
        show_labels = st.toggle("Show box labels", value=True)

        st.markdown('<div class="sidebar-group-label">Model</div>', unsafe_allow_html=True)
        st.markdown(
            f"- **Detector:** `{MODEL_NAME}`\n"
            f"- **Image size:** `{MODEL_IMAGE_SIZE} × {MODEL_IMAGE_SIZE}`\n"
            f"- **Device:** `CPU`"
        )

    tab_detect, tab_results, tab_about = st.tabs(["Detect", "Model results", "About"])

    # ── Tab 1: Detect ────────────────────────────────────────────────────────
    with tab_detect:
        render_class_legend()
        weights_path = PROJECT_ROOT / DEFAULT_WEIGHTS_PATH
        model = load_yolo_model(weights_path)

        if model is None:
            render_missing_weights_card(DEFAULT_WEIGHTS_PATH)
        else:
            st.markdown(
                """
                <div class="dropzone-intro">
                    <div class="dropzone-title">Drag and drop road photos here</div>
                    <p class="dropzone-hint">JPG or PNG &middot; processed in memory, never saved to disk</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            uploaded_files = st.file_uploader(
                "Drag and drop road photos here (JPG or PNG)",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
                label_visibility="collapsed",
            )

            sample_files = _list_sample_images()
            selected_sample: Path | None = None
            if sample_files:
                st.markdown("**Try a sample**")
                btn_cols = st.columns(min(4, len(sample_files)))
                for idx, sample_path in enumerate(sample_files):
                    with btn_cols[idx % len(btn_cols)]:
                        if st.button(sample_path.name, key=f"sample_{idx}"):
                            st.session_state["active_sample"] = str(sample_path)
                if "active_sample" in st.session_state:
                    cand = Path(st.session_state["active_sample"])
                    if cand.exists():
                        selected_sample = cand

            if uploaded_files:
                for idx, uf in enumerate(uploaded_files):
                    if idx > 0:
                        st.divider()
                    _process_and_display_image(
                        name=uf.name,
                        raw_bytes=uf.getvalue(),
                        model=model,
                        conf_thresh=conf_thresh,
                        nms_thresh=nms_thresh,
                        selected_classes=selected_classes,
                        show_labels=show_labels,
                        key_prefix=f"upload_{idx}_{uf.name}",
                    )
            elif selected_sample is not None:
                _process_and_display_image(
                    name=selected_sample.name,
                    raw_bytes=selected_sample.read_bytes(),
                    model=model,
                    conf_thresh=conf_thresh,
                    nms_thresh=nms_thresh,
                    selected_classes=selected_classes,
                    show_labels=show_labels,
                    key_prefix=f"sample_{selected_sample.name}",
                )

    # ── Tab 2: Model results ─────────────────────────────────────────────────
    with tab_results:
        if RESULTS_METRICS_CSV.exists():
            st.subheader("Unified Evaluation Comparison (test vs. India)")
            df_comp = pd.read_csv(RESULTS_METRICS_CSV)
            st.dataframe(_style_comparison_table(df_comp), use_container_width=True, hide_index=True)
            st.caption(
                "How to read this: mAP@0.5 and mAP@0.5:0.95 measure overall box accuracy across all confidence "
                "thresholds (higher is better). Per-class Precision, Recall, and F1 are measured at conf = 0.25. "
                "The India split tests generalization to unseen roads."
            )
        else:
            st.info(
                "No comparison table found at `results/metrics/comparison.csv`. "
                "Run `python scripts/compare_models.py` after Colab evaluation."
            )

        chart_specs = [
            ("comparison_map.png", "mAP@0.5 and mAP@0.5:0.95 — test vs. India"),
            ("comparison_per_class_recall.png", "Per-Class Recall by Model"),
            ("comparison_fps.png", "Inference Speed (FPS)"),
            ("comparison_training_curves.png", "Training Loss Curves"),
        ]
        existing_charts = [
            (PLOTS_DIR / fname, caption)
            for fname, caption in chart_specs
            if (PLOTS_DIR / fname).exists()
        ]
        if existing_charts:
            st.subheader("Evaluation Charts")
            for idx in range(0, len(existing_charts), 2):
                cols = st.columns(2, gap="medium")
                for col, (cpath, caption) in zip(cols, existing_charts[idx : idx + 2]):
                    with col:
                        st.image(str(cpath), caption=caption, use_container_width=True)

    # ── Tab 3: About ─────────────────────────────────────────────────────────
    with tab_about:
        st.subheader("Project Overview")
        st.write(
            "This system detects and classifies pavement distress in road photographs into four "
            "damage categories using deep learning object detectors trained on the RDD2022 benchmark."
        )

        st.subheader("Damage Classes")
        cls_rows = [
            {"Code": code, "Damage Type": meta["name"], "Description": meta["description"]}
            for code, meta in CLASS_META.items()
        ]
        st.table(pd.DataFrame(cls_rows))

        st.subheader("Models & Unified Evaluation")
        st.markdown(
            "- **Baseline CNN:** 5-block convolutional backbone with a single-shot 20×20 anchor grid head, "
            "trained from scratch (no pretrained weights) as a floor score.\n"
            "- **YOLOv8s:** Ultralytics single-stage detector fine-tuned from COCO pretrained weights.\n"
            "- **Faster R-CNN (ResNet-50-FPN-v2):** Torchvision two-stage detector fine-tuned from COCO pretrained weights.\n"
            "- **Unified evaluation:** All three models are trained on the same fixed seed-42 split (`Japan`, `United_States`, "
            "`Norway`, `Czech`, `China_Drone`, `China_MotorBike` — with `India` held out as `test_unseen`) and scored by the "
            "same `evaluator.py` (`conf=0.001`, max `300` detections for mAP; `conf=0.25` for Precision/Recall/F1)."
        )

        st.markdown(
            """
            <div class="limit-card">
                <strong>Honest Limitations</strong>
                <ul style="margin:8px 0 0 18px;">
                    <li>Trained on 6 countries from RDD2022; generalization to unseen India roads scored poorly.</li>
                    <li>Not formally evaluated with ground-truth boxes on Pakistani roads.</li>
                    <li>Czech, Norway, and United States subsets contain zero pothole (D40) labels in the dataset export.</li>
                    <li>This demo is an academic research aid, not a certified safety or civil-engineering inspection tool.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.subheader("Credits")
        st.markdown(
            "- **Dataset:** RDD2022 — Arya et al., *RDD2022: A multi-national image dataset for automatic road damage detection* "
            "([arXiv:2209.08538](https://arxiv.org/abs/2209.08538)), CC BY-SA 4.0.\n"
            "- **Framework:** Ultralytics YOLOv8, PyTorch & Torchvision.\n"
            "- **Course:** CS-380 Artificial Neural Network and Deep Learning, NUTECH Islamabad (Lecturer: Qasim Safeer).\n"
            "- **Team:** Muhammad Aliyan Manzoor, Muhammad Mobeen Mansoor, Abdul Hanan Saqlain, Muhammad Shoaib."
        )


if __name__ == "__main__":
    main()
