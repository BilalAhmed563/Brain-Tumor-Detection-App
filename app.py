import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from PIL import Image
import os

# ==========================
# PAGE CONFIG
# ==========================
st.set_page_config(page_title="Brain Tumor Detection", page_icon="🧠", layout="centered")

st.title("🧠 Brain Tumor MRI Detection")
st.write("Upload a Brain MRI image to check if tumor is detected.")

MODEL_PATH = "models/brain_model.h5"

# ==========================
# LOAD MODEL
# ==========================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

# ==========================
# IMAGE UPLOAD
# ==========================
uploaded_file = st.file_uploader("Upload MRI Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display Image
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_column_width=True)

    # Preprocess
    img = img.resize((160, 160))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    # Prediction
    prediction = model.predict(img_array)
    confidence = prediction[0][0]

    st.write("---")
    st.subheader("Prediction Result")

    if confidence > 0.5:
        st.error(f"🧠 Tumor Detected")
        st.write(f"Confidence: {confidence*100:.2f}%")
    else:
        st.success(f"✅ No Tumor Detected")
        st.write(f"Confidence: {(1-confidence)*100:.2f}%")