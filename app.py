import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image

# Load your trained model
model = load_model("mask_or_notmask11.keras")

# Streamlit page config
st.set_page_config(page_title="😷 Mask Detection App", layout="wide", page_icon="😷")

# App styling
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(to right, #2b5876, #4e4376);
        color: white;
        text-align: center;
    }
    .big-font {
        font-size:28px !important;
        font-weight: bold;
        color: #f5f5f5;
    }
    .prediction {
        font-size:22px !important;
        font-weight: bold;
        color: #00ffcc;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Title
st.title("😷 Real-Time & Image Mask Detection")
st.markdown('<p class="big-font">Detect if you are wearing a mask or not 👇</p>', unsafe_allow_html=True)

# Sidebar for navigation
option = st.sidebar.radio("Choose Mode", ["📸 Upload Image", "🎥 Real-Time Webcam"])

# -----------------------------
# IMAGE UPLOAD MODE
# -----------------------------
if option == "📸 Upload Image":
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_container_width=True)

        # Preprocess image
        img = image.resize((128, 128))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Prediction
        prediction = model.predict(img_array)[0]

        # If model is sigmoid with 1 output neuron
        if prediction.shape[0] == 1:
            label = "Mask 😷" if prediction[0] < 0.5 else "No Mask ❌"
            confidence = (1 - prediction[0]) if label == "Mask 😷" else prediction[0]
        else:
            mask_prob, no_mask_prob = prediction
            label = "Mask 😷" if mask_prob > no_mask_prob else "No Mask ❌"
            confidence = max(mask_prob, no_mask_prob)

        # Display result
        st.markdown(f'<p class="prediction">Prediction: {label} ({confidence*100:.2f}%)</p>', unsafe_allow_html=True)
        st.progress(int(confidence * 100))

# -----------------------------
# REAL-TIME WEBCAM MODE
# -----------------------------
elif option == "🎥 Real-Time Webcam":
    start = st.button("▶️ Start Webcam")
    stop = st.button("⏹ Stop Webcam")

    frame_placeholder = st.empty()

    if start and not stop:
        cap = cv2.VideoCapture(0)

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                st.warning("⚠️ Unable to access webcam.")
                break

            # Preprocessing
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(img, (128, 128))
            resized = np.expand_dims(resized, axis=0) / 255.0

            # Prediction
            pred = model.predict(resized)
            if pred.shape[1] == 1:
                label = "Mask 😷" if pred[0][0] < 0.5 else "No Mask ❌"
            else:
                mask_prob, no_mask_prob = pred[0]
                label = "Mask 😷" if mask_prob > no_mask_prob else "No Mask ❌"

            # Draw label
            color = (0, 255, 0) if "Mask" in label else (255, 0, 0)
            cv2.putText(img, label, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)

            # Display
            frame_placeholder.image(img, channels="RGB")

            # Stop button logic
            if stop:
                cap.release()
                frame_placeholder.empty()
                st.info("🛑 Webcam stopped.")
                break
