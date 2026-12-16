"""Streamlit web application for Road Damage & Pothole Detection."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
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

    col_orig, col_pred = st.columns(2)
    with col_orig:
        st.caption(f"Original — {name} ({bgr_capped.shape[1]}x{bgr_capped.shape[0]})")
        st.image(cv2.cvtColor(bgr_capped, cv2.COLOR_BGR2RGB), use_container_width=True)
    with col_pred:
        st.caption(f"Detected — {summary['total']} region(s)")
        st.image(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

    render_summary_card(summary)

    if summary["total"] == 0:
        st.info("No road damage detected above the current confidence threshold.")
    else:
        st.dataframe(summary["df"], use_container_width=True, hide_index=True)

    dl_col1, dl_col2, _ = st.columns([1, 1, 3])
    stem = Path(name).stem
    with dl_col1:
        st.download_button(
            label="Download annotated PNG",
            data=encode_png_bytes(annotated_bgr),
            file_name=f"{stem}_detected.png",
            mime="image/png",
            key=f"{key_prefix}_png",
        )
    with dl_col2:
        st.download_button(
            label="Download detections CSV",
            data=summary["df"].to_csv(index=False).encode("utf-8"),
            file_name=f"{stem}_detections.csv",
            mime="text/csv",
            key=f"{key_prefix}_csv",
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
        st.subheader("Detection Settings")
        conf_thresh = st.slider(
            "Confidence threshold", min_value=0.05, max_value=0.95, value=0.25, step=0.05
        )
        nms_thresh = st.slider(
            "NMS IoU threshold", min_value=0.10, max_value=0.90, value=0.45, step=0.05
        )
        selected_classes = st.multiselect(
            "Visible damage classes",
            options=ALL_CLASS_CODES,
            default=ALL_CLASS_CODES,
            format_func=lambda c: f"{c} — {CLASS_META[c]['name']}",
        )
        show_labels = st.toggle("Show box labels", value=True)

        st.divider()
        st.caption("Model Configuration")
        st.markdown(
            f"- **Model:** `{MODEL_NAME}`\n"
            f"- **Input size:** `{MODEL_IMAGE_SIZE} × {MODEL_IMAGE_SIZE}`\n"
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
            uploaded_files = st.file_uploader(
                "Upload road photos (JPG or PNG)",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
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
            else:
                st.caption(
                    "Upload one or more road photos above"
                    + (" or select a sample image." if sample_files else ".")
                )

    # ── Tab 2: Model results ─────────────────────────────────────────────────
    with tab_results:
        if RESULTS_METRICS_CSV.exists():
            st.subheader("Unified Evaluation Comparison (test vs. India)")
            df_comp = pd.read_csv(RESULTS_METRICS_CSV)
            st.dataframe(df_comp, use_container_width=True, hide_index=True)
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
                cols = st.columns(2)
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
                <ul style="margin:0.4rem 0 0 1.1rem;">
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
            "- **Institution & Course:** National University of Technology (NUTECH), Islamabad — CS-380 Artificial Neural Network and Deep Learning "
            "(Lecturer: Qasim Safeer).\n"
            "- **Team:** Muhammad Aliyan Manzoor, Muhammad Mobeen Mansoor, Abdul Hanan Saqlain, Muhammad Shoaib."
        )


if __name__ == "__main__":
    main()
