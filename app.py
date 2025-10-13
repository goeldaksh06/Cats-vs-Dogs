import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from PIL import Image

# --- Load your trained model ---
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("cats_vs_dogs_model.keras")
    return model

model = load_model()

# --- Streamlit UI ---
st.title("🐱🐶 Cat vs Dog Classifier")
st.write("Upload an image to see if it’s a **Cat** or a **Dog** 🧠")

# --- Upload image ---
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", use_container_width=True)
    st.write("⏳ Classifying...")

    # --- Preprocess image ---
    img = img.resize((150, 150))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    # --- Predict ---
    prediction = model.predict(img_array)[0][0]
    label = "🐶 Dog" if prediction > 0.5 else "🐱 Cat"
    confidence = prediction if prediction > 0.5 else 1 - prediction

    st.subheader(f"Prediction: {label}")
    st.write(f"Confidence: **{confidence*100:.2f}%**")
