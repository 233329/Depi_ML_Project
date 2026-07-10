"""
Chest X-Ray Pneumonia Classifier — Streamlit App
--------------------------------------------------
Loads a trained MobileNetV2-based model (mobilenetv2_xray.h5) and classifies
an uploaded chest X-ray image as NORMAL or PNEUMONIA.

The preprocessing pipeline (resize -> handle channels -> normalize) mirrors
the training notebook exactly: no changes to the math/logic used at training
time. The only difference is that the image is loaded from an in-memory
Streamlit upload instead of a file path, and the decoder is made robust to
whatever image format the user actually uploads (JPEG/PNG, grayscale/RGB),
since a real user won't always upload a grayscale JPEG the way the notebook
assumed.

Run locally:
    streamlit run app.py
"""

import os
import io

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# ----------------------------------------------------------------------------
# Configuration (overridable via environment variables)
# ----------------------------------------------------------------------------
MODEL_PATH = os.environ.get("MODEL_PATH", "mobilenetv2_xray.h5")
TARGET_SIZE = (224, 224)  # same as notebook

# Same normalization constants used in training (ImageNet mean/std)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Class order must match the label encoding used during training
# (train_dataset used NORMAL / PNEUMONIA folders; binary_crossentropy with
# a single sigmoid output -> class 0 = NORMAL, class 1 = PNEUMONIA)
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]


# ----------------------------------------------------------------------------
# Model loading (cached so it only loads once per session)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model...")
def load_model(model_path: str):
    if not os.path.exists(model_path):
        return None
    return tf.keras.models.load_model(model_path)


# ----------------------------------------------------------------------------
# Preprocessing pipeline — same steps/order/math as the training notebook:
#   Load Image -> Handle Channels -> Resize -> Normalize
# ----------------------------------------------------------------------------
def handle_channels(image_tensor):
    """Convert single-channel (grayscale) images to 3-channel RGB.
    Identical logic to the notebook's handle_channels()."""
    if image_tensor.shape[-1] == 1:
        image_tensor = tf.image.grayscale_to_rgb(image_tensor)
    return image_tensor


def resize_image(image_tensor):
    """Resize to the model's expected input size.
    Identical logic to the notebook's resize_image()."""
    return tf.image.resize(image_tensor, TARGET_SIZE)


def normalize_image(image_tensor):
    """Scale to [0,1] then normalize with ImageNet mean/std.
    Identical logic to the notebook's normalize_image()."""
    img = tf.cast(image_tensor, tf.float32) / 255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    return img


def preprocess_uploaded_image(uploaded_file) -> tf.Tensor:
    """
    Reads an uploaded image (any common format: JPEG/PNG, grayscale or RGB)
    and runs it through the same Handle Channels -> Resize -> Normalize
    pipeline as the training notebook.

    Note: the notebook read files from disk with
    tf.image.decode_jpeg(img, channels=1), assuming grayscale JPEGs from the
    Kaggle dataset. Real user uploads may be PNG or already RGB, so PIL is
    used here to robustly load the file and convert it to single-channel
    grayscale first (matching the notebook's channel=1 assumption), before
    handing off to the exact same handle_channels/resize/normalize functions.
    """
    image = Image.open(io.BytesIO(uploaded_file.getvalue())).convert("L")  # grayscale, like decode_jpeg(channels=1)
    img_array = np.array(image)
    img_tensor = tf.convert_to_tensor(img_array, dtype=tf.uint8)
    img_tensor = tf.expand_dims(img_tensor, axis=-1)  # (H, W) -> (H, W, 1)

    img_tensor = handle_channels(img_tensor)
    img_tensor = resize_image(img_tensor)
    img_tensor = normalize_image(img_tensor)

    return img_tensor


# ----------------------------------------------------------------------------
# Streamlit UI
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Chest X-Ray Pneumonia Classifier", page_icon="🫁", layout="centered")

st.title("🫁 Chest X-Ray Pneumonia Classifier")
st.write(
    "Upload a chest X-ray image and the model will classify it as **NORMAL** "
    "or **PNEUMONIA**. This uses the MobileNetV2 transfer-learning model "
    "trained in the accompanying notebook."
)

model = load_model(MODEL_PATH)

if model is None:
    st.error(
        f"Model file not found at `{MODEL_PATH}`. "
        "Place `mobilenetv2_xray.h5` in the app's working directory "
        "(or set the `MODEL_PATH` environment variable to its location) and rerun."
    )
    st.stop()

uploaded_file = st.file_uploader("Upload a chest X-ray image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    col1, col2 = st.columns(2)

    with col1:
        st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)

    with st.spinner("Running inference..."):
        input_tensor = preprocess_uploaded_image(uploaded_file)
        input_batch = tf.expand_dims(input_tensor, axis=0)  # (1, 224, 224, 3)
        prediction = model.predict(input_batch, verbose=0)

    prob_pneumonia = float(prediction.flatten()[0])
    prob_normal = 1.0 - prob_pneumonia
    predicted_class = CLASS_NAMES[1] if prob_pneumonia >= 0.5 else CLASS_NAMES[0]
    confidence = prob_pneumonia if predicted_class == "PNEUMONIA" else prob_normal

    with col2:
        st.subheader("Prediction")
        if predicted_class == "PNEUMONIA":
            st.error(f"**{predicted_class}**")
        else:
            st.success(f"**{predicted_class}**")
        st.metric("Confidence", f"{confidence * 100:.2f}%")

        st.write("---")
        st.write("Class probabilities:")
        st.progress(prob_normal, text=f"NORMAL: {prob_normal * 100:.2f}%")
        st.progress(prob_pneumonia, text=f"PNEUMONIA: {prob_pneumonia * 100:.2f}%")

    st.caption(
        "⚠️ This tool is for educational/demo purposes only and is not a "
        "substitute for professional medical diagnosis."
    )
else:
    st.info("Upload an image to get a prediction.")
