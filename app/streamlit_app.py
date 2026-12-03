"""DeepFER web app.   Run from the project root:  streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import CLASSES, MODEL_PATH                     # noqa: E402
from src.predict import analyze_image, draw_results, load_model  # noqa: E402

st.set_page_config(page_title="DeepFER", page_icon="🙂", layout="wide")

EMOJI = {"angry": "😠", "disgust": "🤢", "fear": "😨", "happy": "😄",
         "neutral": "😐", "sad": "😢", "surprise": "😲"}


@st.cache_resource
def get_model():
    return load_model()


def show_image(img, caption):
    """st.image that stretches to the column width on both old and new Streamlit."""
    try:
        st.image(img, caption=caption, width="stretch")
    except (TypeError, st.errors.StreamlitAPIException):
        st.image(img, caption=caption, use_container_width=True)


def show_analysis(pil_img, min_neighbors, fallback):
    bgr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    results = analyze_image(bgr, get_model(), min_neighbors=min_neighbors,
                            whole_image_fallback=fallback)
    if not results:
        st.warning("No face detected. Try a clearer, front-facing photo, lower the "
                   "detection strictness, or enable 'treat image as a face crop'.")
        return
    left, right = st.columns([3, 2])
    annotated = draw_results(bgr, results)
    with left:
        show_image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), "Detected faces")
    with right:
        for i, r in enumerate(results, 1):
            st.subheader(f"Face {i}: {EMOJI[r['label']]} {r['label'].title()} "
                         f"({r['confidence'] * 100:.1f}%)")
            st.bar_chart({c: r["probs"][c] for c in CLASSES}, horizontal=True,
                         height=250)


st.title("🙂 DeepFER - Facial Emotion Recognition")
st.caption("A CNN trained on 7 emotions: " + ", ".join(CLASSES))

if not Path(MODEL_PATH).exists():
    st.error(f"Trained model not found at {MODEL_PATH}. Run `python -m src.train` first.")
    st.stop()

with st.sidebar:
    st.header("Settings")
    min_neighbors = st.slider("Face-detection strictness", 2, 10, 5,
                              help="Higher = fewer false detections, may miss faces.")
    fallback = st.checkbox("Treat image as a face crop if no face is found", True)
    st.markdown("---")
    st.caption("Tip: use a well-lit, front-facing photo. Accuracy on the FER test set "
               "is shown in the project README.")

tab_up, tab_cam = st.tabs(["📁 Upload image", "📷 Camera"])
with tab_up:
    f = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if f:
        show_analysis(Image.open(f), min_neighbors, fallback)
with tab_cam:
    snap = st.camera_input("Take a picture")
    if snap:
        show_analysis(Image.open(snap), min_neighbors, fallback)
    st.caption("For continuous real-time recognition run "
               "`python app/realtime_webcam.py`.")
