
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import cv2

from pathlib import Path
from PIL import Image, ImageOps

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="wide"
)

st.title("🌿 Automated Plant Disease Detection")

st.write(
    "Upload a plant leaf image to identify "
    "its predicted disease category."
)

st.divider()

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "plant_disease_model.keras"

CLASS_PATH = BASE_DIR / "models" / "class_names.json"


@st.cache_resource
def load_resources():

    # Load trained model.
    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    with open(CLASS_PATH, "r") as file:
        class_names = json.load(file)

    if not isinstance(class_names, list):
        raise ValueError(
            "class_names.json must contain a JSON list."
        )

    if model.output_shape[-1] != len(class_names):
        raise ValueError(
            "Model output count does not match "
            "the number of disease categories."
        )

    base_model = model.get_layer("efficientnetb0")

    feature_model = tf.keras.Model(
        inputs=base_model.inputs,
        outputs=[
            base_model.get_layer("top_conv").output,
            base_model.output
        ]
    )

    base_index = next(
        i for i, layer in enumerate(model.layers)
        if layer.name == "efficientnetb0"
    )

    classifier_layers = model.layers[base_index + 1:]

    return (
        model,
        class_names,
        feature_model,
        classifier_layers
    )


try:

    (
        model,
        class_names,
        feature_model,
        classifier_layers
    ) = load_resources()

    st.success(
        "Plant disease detection model loaded successfully!"
    )

except Exception as error:

    st.error(
        f"Model loading failed: {error}"
    )

    st.exception(error)

    st.stop()


def generate_gradcam(image_array, class_index):

    with tf.GradientTape() as tape:

        # Apply the model's original augmentation layer.
        augmented_image = model.layers[1](
            image_array,
            training=False
        )

        conv_outputs, features = feature_model(
            augmented_image,
            training=False
        )


        x = features

        for layer in classifier_layers:
            x = layer(x)

        predictions = x

        loss = predictions[:, class_index]

    grads = tape.gradient(
        loss,
        conv_outputs
    )

    if grads is None:
        raise ValueError(
            "Could not calculate Grad-CAM gradients."
        )


    weights = tf.reduce_mean(
        grads,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * weights,
        axis=-1
    )

    heatmap = tf.maximum(
        heatmap,
        0
    )

    # Normalize heatmap.
    heatmap = heatmap / (
        tf.reduce_max(heatmap) + 1e-8
    )

    return heatmap.numpy()


uploaded_file = st.file_uploader(
    "Choose a plant leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    try:

        image = ImageOps.exif_transpose(
            Image.open(uploaded_file)
        ).convert("RGB")

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Uploaded Leaf Image")

            st.image(
                image,
                use_container_width=True
            )

        with col2:

            st.subheader("Disease Prediction")

            if st.button(
                "Detect Plant Disease",
                type="primary",
                use_container_width=True
            ):

                with st.spinner(
                    "Analysing plant leaf image..."
                ):


                    resized_image = image.resize(
                        (224, 224)
                    )

                    image_array = np.asarray(
                        resized_image,
                        dtype=np.float32
                    )

                    image_array = np.expand_dims(
                        image_array,
                        axis=0
                    )


                    predictions = model.predict(
                        image_array,
                        verbose=0
                    )[0]

                    predicted_index = int(
                        np.argmax(predictions)
                    )

                    confidence = float(
                        predictions[predicted_index]
                    ) * 100

                    predicted_class = class_names[
                        predicted_index
                    ]

                    display_name = (
                        predicted_class
                        .replace("___", " - ")
                        .replace("_", " ")
                    )

                    st.success(
                        f"Predicted Category: {display_name}"
                    )

                    st.metric(
                        "Prediction Confidence",
                        f"{confidence:.2f}%"
                    )

                    st.progress(
                        float(confidence / 100)
                    )

                    if confidence < 60:

                        st.warning(
                            "The model is not very confident. "
                            "Please verify the result."
                        )


                    st.subheader(
                        "Other Possible Categories"
                    )

                    top_indices = np.argsort(
                        predictions
                    )[-3:][::-1]

                    for index in top_indices:

                        category = (
                            class_names[index]
                            .replace("___", " - ")
                            .replace("_", " ")
                        )

                        probability = (
                            float(predictions[index]) * 100
                        )

                        st.write(
                            f"**{category}:** "
                            f"{probability:.2f}%"
                        )


                    st.divider()

                    st.subheader(
                        "Grad-CAM Heatmap"
                    )

                    try:

                        heatmap = generate_gradcam(
                            image_array,
                            predicted_index
                        )

                        # Resize heatmap.
                        heatmap = cv2.resize(
                            heatmap,
                            (224, 224)
                        )

                        heatmap = np.uint8(
                            255 * heatmap
                        )

                        # Apply color map.
                        colored_heatmap = cv2.applyColorMap(
                            heatmap,
                            cv2.COLORMAP_JET
                        )

                        # Convert original image to BGR.
                        original = cv2.cvtColor(
                            np.asarray(resized_image),
                            cv2.COLOR_RGB2BGR
                        )

                        # Combine original image and heatmap.
                        overlay = cv2.addWeighted(
                            original,
                            0.6,
                            colored_heatmap,
                            0.4,
                            0
                        )

                        # Convert back to RGB.
                        overlay = cv2.cvtColor(
                            overlay,
                            cv2.COLOR_BGR2RGB
                        )

                        st.image(
                            overlay,
                            caption=(
                                "Grad-CAM Visualization - "
                                "Highlighted areas show "
                                "regions influencing the prediction."
                            ),
                            use_container_width=True
                        )

                    except Exception as error:

                        st.warning(
                            f"Grad-CAM generation failed: {error}"
                        )

                        st.exception(error)


                    st.divider()

                    st.subheader(
                        "General Guidance"
                    )

                    if "healthy" in predicted_class.lower():

                        st.info(
                            "The model predicts a healthy leaf. "
                            "Continue regular plant monitoring "
                            "and maintain proper plant care."
                        )

                    else:

                        st.warning(
                            "The model predicts a possible "
                            "plant disease category. "
                            "Inspect the plant carefully and "
                            "consult an agricultural expert "
                            "before selecting a treatment."
                        )

    except Exception as error:

        st.error(
            f"Image processing failed: {error}"
        )

        st.exception(error)


st.divider()

st.caption(
    "🌿 Automated Plant Disease Detection System"
)

st.caption(
    "This application provides educational AI predictions. "
    "It does not replace professional agricultural inspection. "
    "Prediction confidence does not guarantee correctness."
)
