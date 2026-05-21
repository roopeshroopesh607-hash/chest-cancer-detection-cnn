import streamlit as st
import numpy as np
import cv2
from PIL import Image
from tensorflow.keras.models import load_model

# -----------------------------
# PAGE CONFIGURATION
# -----------------------------
st.set_page_config(
    page_title="Chest X-Ray Cancer Detection",
    page_icon="🫁",
    layout="wide"
)

# -----------------------------
# CONFIGURATION
# -----------------------------
IMG_SIZE = 128

# -----------------------------
# LOAD TRAINED MODEL
# -----------------------------
model = load_model("chest_cancer_model.h5")

# -----------------------------
# HEADER SECTION
# -----------------------------
st.markdown(
    """
    <h1 style='text-align: center;'>🫁 Chest X-Ray Cancer Detection System</h1>
    <p style='text-align: center; font-size:18px;'>
    Deep Learning based Medical Image Analysis
    </p>
    """,
    unsafe_allow_html=True
)

st.markdown("---")

# -----------------------------
# ABOUT SECTION
# -----------------------------
st.info(
    "📌 **About this System**\n\n"
    "• Upload a chest X-ray image\n"
    "• The CNN model predicts whether cancer-related abnormalities are present\n"
    "• Visually abnormal regions are highlighted in **red** for interpretation\n\n"
    "**Note:** This system is developed strictly for academic and research purposes."
)

# -----------------------------
# FILE UPLOAD SECTION
# -----------------------------
st.markdown("## 📤 Upload Chest X-Ray Image")

uploaded_file = st.file_uploader(
    "Supported formats: JPG, JPEG, PNG",
    type=["jpg", "jpeg", "png"]
)

# -----------------------------
# IMAGE PREPROCESSING
# -----------------------------
def preprocess_for_model(image):
    image = image.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# -----------------------------
# RED HIGHLIGHTING FUNCTION
# -----------------------------
def highlight_abnormal_regions(image_rgb):
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)

    _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)

    kernel = np.ones((5, 5), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    red_mask = np.zeros_like(image_rgb)
    red_mask[:, :, 0] = thresh  # Red channel only

    overlay = cv2.addWeighted(image_rgb, 0.7, red_mask, 0.3, 0)
    return overlay

# -----------------------------
# MAIN PROCESSING
# -----------------------------
if uploaded_file is not None:
    col1, col2 = st.columns(2)

    image = Image.open(uploaded_file).convert("RGB")
    image_np = np.array(image)

    with col1:
        st.markdown("### 🖼 Uploaded Chest X-Ray")
        st.image(image_np, width=500)

    model_input = preprocess_for_model(image)
    confidence = model.predict(model_input)[0][0]

    with col2:
        st.markdown("### 📊 Prediction Result")

        if confidence > 0.5:
            st.error("⚠️ Cancer Detected")
            st.metric("Prediction Confidence", f"{confidence*100:.2f} %")

            highlighted_image = highlight_abnormal_regions(image_np)

            st.markdown("### 🔴 Highlighted Abnormal Regions")
            st.image(highlighted_image, width=500)

            # 🔹 IMPORTANT DIAPHRAGM MESSAGE
            st.info(
                "ℹ️ **Visualization Note**\n\n"
                "The highlighted regions may also include the **diaphragm and surrounding chest structures**, "
                "as they are part of the chest X-ray image. Highlighting is based on visual intensity patterns "
                "and does not indicate exact cancer localization."
            )

        else:
            st.success("✅ Normal Chest X-ray")
            st.metric("Prediction Confidence", f"{(1-confidence)*100:.2f} %")

# -----------------------------
# FOOTER / DISCLAIMER
# -----------------------------
st.markdown("---")
st.caption(
    "⚠️ **Disclaimer:** This application is developed for academic and research purposes only. "
    "It is not intended for real-world medical diagnosis or clinical use."
)
