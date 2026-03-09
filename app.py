import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# =========================
# Page Config
# =========================
st.set_page_config(
    page_title="Plant Disease Classification App",
    page_icon="🌿",
    layout="centered"
)

# =========================
# Custom CSS
# =========================
st.markdown("""
<style>
html, body, [class*="css"] {
    font-family: 'Segoe UI', sans-serif;
}
.stApp {
    background: linear-gradient(135deg, #f4fff8 0%, #eef7ff 100%);
}
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 900px;
}
.title-box {
    background: linear-gradient(90deg, #198754, #2ec4b6, #4cc9f0);
    padding: 22px;
    border-radius: 20px;
    color: white;
    text-align: center;
    box-shadow: 0 8px 24px rgba(0,0,0,0.12);
    margin-bottom: 18px;
}
.info-card {
    background: white;
    border-radius: 18px;
    padding: 18px;
    box-shadow: 0 6px 18px rgba(0,0,0,0.08);
    margin-bottom: 14px;
}
.result-card {
    background: linear-gradient(90deg, #d8f3dc, #e0fbfc);
    border-radius: 18px;
    padding: 20px;
    box-shadow: 0 6px 18px rgba(0,0,0,0.08);
    margin-top: 10px;
    margin-bottom: 12px;
}
.sub-card {
    background: white;
    border-radius: 16px;
    padding: 16px;
    box-shadow: 0 6px 18px rgba(0,0,0,0.07);
    margin-top: 10px;
}
.footer-box {
    text-align: center;
    color: #4f4f4f;
    font-size: 14px;
    margin-top: 24px;
    padding: 12px;
}
.small-muted {
    color: #666;
    font-size: 14px;
}
.section-title {
    color: #0f5132;
    font-weight: 700;
    margin-bottom: 8px;
}
.badge {
    display: inline-block;
    background: #e9f7ef;
    color: #146c43;
    padding: 6px 10px;
    border-radius: 999px;
    font-size: 13px;
    margin-top: 6px;
}
</style>
""", unsafe_allow_html=True)

# =========================
# Config
# =========================
IMG_SIZE = 128
MODEL_PATH = Path("model/plant_disease_from_root_images.keras")
CLASSES_PATH = Path("model/plant_classes.json")

# =========================
# Label Mapping
# =========================
DISEASE_MAP = {
    "YLCV_NREC": "Tomato Yellow Leaf Curl Virus",
    "YLCV_GCREC": "Tomato Yellow Leaf Curl Virus",
    "UF.GRC_YLCV_Lab": "Tomato Yellow Leaf Curl Virus",
}

SOURCE_MAP = {
    "YLCV_NREC": "NREC field sample",
    "YLCV_GCREC": "GCREC field sample",
    "UF.GRC_YLCV_Lab": "Lab sample",
}

DISEASE_INFO = {
    "Tomato Yellow Leaf Curl Virus": {
        "about": (
            "Tomato Yellow Leaf Curl Virus is a serious viral disease of tomato plants. "
            "It can reduce plant growth, affect leaf shape and color, and lower crop yield."
        ),
        "symptoms": [
            "Yellowing of leaves",
            "Upward leaf curling",
            "Reduced leaf size",
            "Stunted plant growth",
            "Lower fruit production"
        ],
        "prevention": [
            "Use healthy and disease-free seedlings",
            "Control whiteflies, which can spread the virus",
            "Remove infected plants early",
            "Use resistant tomato varieties when possible",
            "Keep the field clean and control weeds"
        ]
    }
}

def map_disease(label: str) -> str:
    return DISEASE_MAP.get(label, label.replace("_", " ").replace(".", " "))

def map_source(label: str) -> str:
    return SOURCE_MAP.get(label, "Unknown source")

# =========================
# Load Model + Classes
# =========================
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_data
def load_classes():
    if not CLASSES_PATH.exists():
        raise FileNotFoundError(f"Classes file not found: {CLASSES_PATH}")
    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

# =========================
# Preprocess
# =========================
def preprocess_image(uploaded_image: Image.Image) -> np.ndarray:
    image = uploaded_image.convert("RGB")
    image = image.resize((IMG_SIZE, IMG_SIZE))
    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)
    return image_array

# =========================
# Predict
# =========================
def predict(model, class_names, uploaded_image: Image.Image):
    image_array = preprocess_image(uploaded_image)
    preds = model.predict(image_array, verbose=0)[0]

    pred_idx = int(np.argmax(preds))
    confidence = float(np.max(preds))

    top3_idx = np.argsort(preds)[::-1][:3]
    top3 = [(class_names[int(i)], float(preds[int(i)])) for i in top3_idx]

    return class_names[pred_idx], confidence, top3

# =========================
# Header
# =========================
st.markdown("""
<div class="title-box">
    <h1 style="margin-bottom:8px;">🌿 Plant Disease Classification App</h1>
    <p style="margin:0; font-size:17px;">
        Upload a leaf image to predict the plant disease and view confidence, source type, and basic disease information.
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="info-card">
    <div class="section-title">About this project</div>
    This deep learning app uses a trained <b>MobileNetV2</b> model to classify plant leaf disease images.
    It predicts the most likely disease class, shows confidence scores, and displays the top 3 predictions.
</div>
""", unsafe_allow_html=True)

# =========================
# Load resources
# =========================
try:
    model = load_model()
    class_names = load_classes()
except Exception as e:
    st.error(f"Startup error: {e}")
    st.stop()

# =========================
# Upload
# =========================
uploaded_file = st.file_uploader(
    "Upload a plant leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    col1, col2 = st.columns([1.15, 1])

    with col1:
        st.image(image, caption="Uploaded Image", use_container_width=True)

    with col2:
        st.markdown("""
        <div class="sub-card">
            <div class="section-title">How prediction works</div>
            <div class="small-muted">
                The image is resized, passed through the trained model, and compared across learned classes.
                The app then shows the best matching disease label and the top alternative predictions.
            </div>
        </div>
        """, unsafe_allow_html=True)

    if st.button("Predict Disease", use_container_width=True):
        try:
            predicted_class, confidence, top3 = predict(model, class_names, image)

            predicted_disease = map_disease(predicted_class)
            predicted_source = map_source(predicted_class)

            # Result card
            st.markdown(f"""
            <div class="result-card">
                <div class="section-title" style="font-size:24px;">Prediction Result</div>
                <p style="font-size:26px; font-weight:800; color:#081c15; margin-bottom:8px;">
                    {predicted_disease}
                </p>
                <div class="badge">Source / sample type: {predicted_source}</div>
                <p class="small-muted" style="margin-top:10px;">
                    This is the most likely disease class predicted by the model for the uploaded leaf image.
                </p>
            </div>
            """, unsafe_allow_html=True)

            # Confidence
            st.subheader("Confidence Score")
            st.progress(min(max(confidence, 0.0), 1.0))
            st.write(f"**Confidence:** {confidence:.4f} ({confidence * 100:.2f}%)")

            # Top 3 predictions
            st.subheader("Top 3 Predictions")
            for i, (label, score) in enumerate(top3, start=1):
                disease_name = map_disease(label)
                source_name = map_source(label)

                st.markdown(f"""
                <div class="sub-card">
                    <b>{i}. {disease_name}</b><br>
                    <span class="small-muted">Source / sample type: {source_name}</span>
                </div>
                """, unsafe_allow_html=True)
                st.progress(min(max(score, 0.0), 1.0))
                st.write(f"Score: **{score:.4f}** ({score * 100:.2f}%)")

            # Disease Information
            disease_info = DISEASE_INFO.get(predicted_disease)
            if disease_info:
                st.subheader("Disease Information")

                st.markdown(f"""
                <div class="sub-card">
                    <div class="section-title">What is this disease?</div>
                    <div class="small-muted">{disease_info['about']}</div>
                </div>
                """, unsafe_allow_html=True)

                sym_col, prev_col = st.columns(2)

                with sym_col:
                    st.markdown("""
                    <div class="sub-card">
                        <div class="section-title">Common Symptoms</div>
                    """, unsafe_allow_html=True)
                    for item in disease_info["symptoms"]:
                        st.write(f"- {item}")
                    st.markdown("</div>", unsafe_allow_html=True)

                with prev_col:
                    st.markdown("""
                    <div class="sub-card">
                        <div class="section-title">Basic Prevention Tips</div>
                    """, unsafe_allow_html=True)
                    for item in disease_info["prevention"]:
                        st.write(f"- {item}")
                    st.markdown("</div>", unsafe_allow_html=True)

            # Short summary
            st.subheader("Simple Summary")
            st.info(
                f"The uploaded leaf image was predicted as **{predicted_disease}** "
                f"with **{confidence * 100:.2f}% confidence**. "
                f"The sample most closely matched the **{predicted_source}** group."
            )

        except Exception as e:
            st.error(f"Prediction error: {e}")

# =========================
# Footer
# =========================
st.markdown("""
<div class="footer-box">
    Built with ❤️ using <b>TensorFlow</b>, <b>MobileNetV2</b>, and <b>Streamlit</b>
</div>
""", unsafe_allow_html=True)