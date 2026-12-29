import hashlib
import html
import json
from datetime import datetime
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "plant_disease_model.keras"
CLASS_PATH = BASE_DIR / "models" / "class_names.json"
IMAGE_SIZE = (224, 224)

COLOR_MAPS = {
    "Jet (classic)": cv2.COLORMAP_JET,
    "Inferno": cv2.COLORMAP_INFERNO,
    "Viridis": cv2.COLORMAP_VIRIDIS,
}


# ---------- Look and feel ----------

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(160deg, #eef5ea 0%, #dcebd9 55%, #cfe3d4 100%);
        color: #1f2d24;
    }
    header[data-testid="stHeader"] { background: transparent; }
    section[data-testid="stSidebar"] { background: #1e3d2f; }
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] label { color: #eef5ea; }

    .banner {
        background: linear-gradient(120deg, #1e3d2f, #3f7d55);
        padding: 28px 32px;
        border-radius: 16px;
        margin-bottom: 20px;
    }
    .banner h1 { color: #ffffff; margin: 0; padding: 0; font-size: 2rem; }
    .banner p { color: #d7ead9; margin: 8px 0 0 0; }

    .card {
        background: #ffffff;
        border-radius: 14px;
        padding: 16px 20px;
        border-left: 5px solid #3f7d55;
        box-shadow: 0 4px 14px rgba(30, 61, 47, 0.10);
        min-height: 108px;
        margin-bottom: 12px;
    }
    .card small { color: #5c7064; text-transform: uppercase; letter-spacing: 0.05em; }
    .card div { font-size: 1.35rem; font-weight: 700; color: #1e3d2f; margin-top: 6px; }
    .card.alert { border-left-color: #c9822b; }
    </style>
    """,
    unsafe_allow_html=True,
)


def show_card(column, title, value, alert=False):
    style = "card alert" if alert else "card"
    column.markdown(
        f'<div class="{style}"><small>{title}</small>'
        f"<div>{html.escape(str(value))}</div></div>",
        unsafe_allow_html=True,
    )


def clean_name(class_name):
    return class_name.replace("___", " - ").replace("_", " ")


# ---------- Model ----------

@st.cache_resource
def load_resources():
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    with open(CLASS_PATH, "r") as file:
        class_names = json.load(file)

    if not isinstance(class_names, list):
        raise ValueError("class_names.json must contain a JSON list.")

    if model.output_shape[-1] != len(class_names):
        raise ValueError(
            "Model output count does not match the number of disease categories."
        )

    # Split the network so Grad-CAM can reach the last convolution layer
    base_model = model.get_layer("efficientnetb0")
    feature_model = tf.keras.Model(
        inputs=base_model.inputs,
        outputs=[base_model.get_layer("top_conv").output, base_model.output],
    )

    base_index = next(
        i for i, layer in enumerate(model.layers) if layer.name == "efficientnetb0"
    )
    classifier_layers = model.layers[base_index + 1:]

    return model, class_names, feature_model, classifier_layers


def generate_gradcam(image_array, class_index):
    with tf.GradientTape() as tape:
        # layers[1] is the augmentation layer, kept inactive here
        augmented = model.layers[1](image_array, training=False)
        conv_outputs, x = feature_model(augmented, training=False)

        for layer in classifier_layers:
            x = layer(x)

        loss = x[:, class_index]

    grads = tape.gradient(loss, conv_outputs)
    if grads is None:
        raise ValueError("Could not calculate Grad-CAM gradients.")

    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_outputs[0] * weights, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)

    return heatmap.numpy()


def make_overlay(image, heatmap, strength, color_map):
    heatmap = cv2.resize(heatmap, IMAGE_SIZE)
    colored = cv2.applyColorMap(np.uint8(255 * heatmap), color_map)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)

    original = np.asarray(image.resize(IMAGE_SIZE))
    return cv2.addWeighted(original, 1 - strength, colored, strength, 0)


def analyse(image):
    image_array = np.asarray(image.resize(IMAGE_SIZE), dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array, verbose=0)[0]
    best = int(np.argmax(predictions))

    # A heatmap failure should not hide the prediction itself
    heatmap, heatmap_error = None, None
    try:
        heatmap = generate_gradcam(image_array, best)
    except Exception as error:
        heatmap_error = str(error)

    return {
        "predictions": predictions,
        "best": best,
        "heatmap": heatmap,
        "heatmap_error": heatmap_error,
    }


# ---------- Page ----------

st.markdown(
    '<div class="banner"><h1>🌿 Plant Disease Detection</h1>'
    "<p>Upload a leaf photo to get a predicted category, "
    "see where the model looked and keep track of your checks.</p></div>",
    unsafe_allow_html=True,
)

try:
    model, class_names, feature_model, classifier_layers = load_resources()
except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.exception(error)
    st.stop()

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Low confidence warning below (%)", 30, 95, 60)
    top_n = st.slider(
        "Categories to compare", 1, min(10, len(class_names)), min(5, len(class_names))
    ) if len(class_names) > 1 else 1
    strength = st.slider("Heatmap strength", 0.1, 0.9, 0.4)
    map_name = st.selectbox("Heatmap colours", list(COLOR_MAPS))

    st.divider()
    st.subheader("Model")
    st.write("Backbone: EfficientNetB0")
    st.write(f"Categories: {len(class_names)}")

    with st.expander("Supported categories"):
        for name in class_names:
            st.write(clean_name(name))

uploaded_file = st.file_uploader(
    "Choose a plant leaf image", type=["jpg", "jpeg", "png"]
)

image = None
result = None

if uploaded_file is not None:
    try:
        image = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
        file_id = hashlib.md5(uploaded_file.getvalue()).hexdigest()

        # Drop the old result when a different picture is uploaded
        if st.session_state.get("file_id") != file_id:
            st.session_state.file_id = file_id
            st.session_state.result = None

        if st.button("Detect Plant Disease", type="primary"):
            with st.spinner("Checking the leaf..."):
                result = analyse(image)

            st.session_state.result = result
            best = result["best"]
            st.session_state.history.append(
                {
                    "Time": datetime.now().strftime("%d %b %Y, %H:%M:%S"),
                    "File": uploaded_file.name,
                    "Prediction": clean_name(class_names[best]),
                    "Confidence (%)": round(float(result["predictions"][best]) * 100, 2),
                }
            )

        result = st.session_state.get("result")

    except Exception as error:
        st.error(f"Image processing failed: {error}")
        st.exception(error)

overview_tab, heatmap_tab, guide_tab, history_tab = st.tabs(
    ["Diagnosis", "Heatmap", "Guidance", "History"]
)

with overview_tab:
    if image is None:
        st.info("Upload a clear, well lit photo of a single leaf to begin.")
    elif result is None:
        st.image(image, width=350)
        st.info("Press **Detect Plant Disease** to analyse this leaf.")
    else:
        predictions = result["predictions"]
        best = result["best"]
        confidence = float(predictions[best]) * 100
        healthy = "healthy" in class_names[best].lower()
        unsure = confidence < threshold

        first, second, third = st.columns(3)
        show_card(first, "Prediction", clean_name(class_names[best]), not healthy)
        show_card(second, "Confidence", f"{confidence:.2f}%", unsure)
        show_card(
            third,
            "Leaf status",
            "Looks healthy" if healthy else "Possible disease",
            not healthy,
        )

        if unsure:
            st.warning("The model is not very confident. Please verify the result.")

        left, right = st.columns([2, 3])
        left.image(image, caption="Uploaded leaf", use_container_width=True)

        top = np.argsort(predictions)[-top_n:][::-1]
        scores = pd.DataFrame(
            {
                "Category": [clean_name(class_names[i]) for i in top],
                "Probability": [float(predictions[i]) * 100 for i in top],
            }
        )

        chart = (
            alt.Chart(scores)
            .mark_bar(color="#3f7d55", cornerRadiusEnd=4)
            .encode(
                x=alt.X("Probability:Q", title="Probability (%)",
                        scale=alt.Scale(domain=[0, 100])),
                y=alt.Y("Category:N", sort="-x", title=None,
                        axis=alt.Axis(labelLimit=260)),
                tooltip=["Category", alt.Tooltip("Probability:Q", format=".2f")],
            )
            .properties(height=alt.Step(36))
        )

        with right:
            st.subheader("Closest matches")
            st.altair_chart(chart, use_container_width=True)

        report = (
            "Plant Disease Detection Report\n"
            f"File: {uploaded_file.name}\n"
            f"Prediction: {clean_name(class_names[best])}\n"
            f"Confidence: {confidence:.2f}%\n\n"
            "This is an educational AI prediction, not a professional diagnosis.\n"
        )
        st.download_button("Download report", report, "leaf_report.txt")

with heatmap_tab:
    if result is None:
        st.info("The heatmap appears after a leaf has been analysed.")
    elif result["heatmap"] is None:
        st.warning(f"Grad-CAM generation failed: {result['heatmap_error']}")
    else:
        overlay = make_overlay(image, result["heatmap"], strength, COLOR_MAPS[map_name])
        left, right = st.columns(2)
        left.image(image.resize(IMAGE_SIZE), caption="Model input",
                   use_container_width=True)
        right.image(overlay, caption="Grad-CAM overlay", use_container_width=True)
        st.caption(
            "Stronger colours mark the areas that influenced the prediction most. "
            "They do not outline the exact diseased region."
        )

with guide_tab:
    if result is None:
        st.info("Guidance appears after a leaf has been analysed.")
    elif "healthy" in class_names[result["best"]].lower():
        st.success(
            "The model predicts a healthy leaf. Continue regular monitoring "
            "and proper plant care."
        )
    else:
        st.warning(
            "The model predicts a possible disease. Inspect the plant carefully "
            "and consult an agricultural expert before selecting a treatment."
        )

    st.markdown(
        """
        **For a better photo**
        - Use daylight and avoid harsh shadows
        - Keep one leaf in focus, filling most of the frame
        - Use a plain background where possible
        """
    )

with history_tab:
    if not st.session_state.history:
        st.info("Your checks from this session will be listed here.")
    else:
        history = pd.DataFrame(st.session_state.history)
        st.dataframe(history, use_container_width=True, hide_index=True)

        left, right = st.columns(2)
        left.download_button(
            "Download history (CSV)",
            history.to_csv(index=False),
            "leaf_history.csv",
            "text/csv",
        )
        if right.button("Clear history"):
            st.session_state.history = []
            st.rerun()

st.divider()
st.caption(
    "This application provides educational AI predictions. It does not replace "
    "professional agricultural inspection, and confidence does not guarantee correctness."
)