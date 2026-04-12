import os

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageEnhance, ImageOps
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet50_preprocess_input

MODEL_CONFIGS = {
    "cnn": {
        "label": "Baseline CNN",
        "model_path": "models/cnn_brain_tumor_model.h5",
        "legacy_model_path": "models/brain_tumor_model.h5",
        "accuracy_plot": "outputs/accuracy_cnn.png",
        "legacy_accuracy_plot": "outputs/accuracy.png",
        "confusion_matrix": "outputs/confusion_matrix_cnn.png",
        "legacy_confusion_matrix": "outputs/confusion_matrix.png",
        "classification_report": "outputs/classification_report_cnn.csv",
        "legacy_classification_report": "outputs/classification_report.csv",
    },
    "resnet50": {
        "label": "ResNet50 Transfer Learning",
        "model_path": "models/resnet50_brain_tumor_model.h5",
        "accuracy_plot": "outputs/accuracy_resnet50.png",
        "confusion_matrix": "outputs/confusion_matrix_resnet50.png",
        "classification_report": "outputs/classification_report_resnet50.csv",
    },
}
LABELS = ["Glioma Tumor", "Meningioma Tumor", "No Tumor", "Pituitary Tumor"]
ENSEMBLE_MODEL_KEY = "ensemble"


st.set_page_config(
    page_title="Brain Tumor Detector AI",
    page_icon="🧠",
    layout="centered",
)


def resolve_existing_path(*paths):
    for path in paths:
        if path and os.path.exists(path):
            return path
    return None


def is_git_lfs_pointer(path):
    with open(path, "rb") as file_handle:
        return file_handle.read(64).startswith(b"version https://git-lfs.github.com/spec")


def get_available_models():
    available_models = {}
    for model_key, config in MODEL_CONFIGS.items():
        model_path = resolve_existing_path(config.get("model_path"), config.get("legacy_model_path"))
        if model_path and not is_git_lfs_pointer(model_path):
            available_models[model_key] = {**config, "resolved_model_path": model_path}
    if "cnn" in available_models and "resnet50" in available_models:
        available_models[ENSEMBLE_MODEL_KEY] = {
            "label": "Ensemble (CNN + ResNet50)",
            "members": ["cnn", "resnet50"],
            "accuracy_plot": None,
            "confusion_matrix": "outputs/confusion_matrix_ensemble.png",
            "classification_report": "outputs/classification_report_ensemble.csv",
        }
    return available_models


@st.cache_resource
def load_model(model_path):
    return tf.keras.models.load_model(model_path)


def load_selected_models(model_key, available_models):
    if model_key == ENSEMBLE_MODEL_KEY:
        return {
            member_key: load_model(available_models[member_key]["resolved_model_path"])
            for member_key in available_models[model_key]["members"]
        }
    return {model_key: load_model(available_models[model_key]["resolved_model_path"])}


def preprocess_image(image, model_key):
    prepared_image = prepare_input_image(image)
    processed_img = ImageOps.fit(prepared_image, (224, 224), Image.Resampling.LANCZOS).convert("RGB")
    img_array = np.asarray(processed_img, dtype=np.float32)
    if model_key == "resnet50":
        img_array = resnet50_preprocess_input(img_array)
    else:
        img_array = img_array / 255.0
    return processed_img, img_array[np.newaxis, ...]


def crop_to_content(image):
    grayscale = image.convert("L")
    image_array = np.array(grayscale)
    foreground_mask = image_array > 20

    if not np.any(foreground_mask):
        return image

    coordinates = np.argwhere(foreground_mask)
    top_left = coordinates.min(axis=0)
    bottom_right = coordinates.max(axis=0) + 1
    top, left = top_left
    bottom, right = bottom_right

    # Keep a small margin so the brain region is not cropped too tightly.
    margin = 8
    left = max(0, left - margin)
    top = max(0, top - margin)
    right = min(image.width, right + margin)
    bottom = min(image.height, bottom + margin)
    return image.crop((left, top, right, bottom))


def prepare_input_image(image):
    cleaned = image.convert("RGB")
    cleaned = crop_to_content(cleaned)
    cleaned = ImageOps.exif_transpose(cleaned)
    cleaned = ImageOps.autocontrast(cleaned, cutoff=1)
    cleaned = ImageEnhance.Contrast(cleaned).enhance(1.2)
    cleaned = ImageEnhance.Sharpness(cleaned).enhance(1.1)
    return cleaned


def predict_with_ensemble(image, models):
    processed_img, cnn_input = preprocess_image(image, "cnn")
    _, resnet_input = preprocess_image(image, "resnet50")
    cnn_probs = models["cnn"].predict(cnn_input, verbose=0)[0]
    resnet_probs = models["resnet50"].predict(resnet_input, verbose=0)[0]
    ensemble_probs = (cnn_probs + resnet_probs) / 2.0
    member_predictions = {
        "Baseline CNN": cnn_probs,
        "ResNet50 Transfer Learning": resnet_probs,
    }
    return processed_img, ensemble_probs, member_predictions


def get_ensemble_gradcam(image, models, result_idx):
    member_inputs = {}
    processed_img, member_inputs["cnn"] = preprocess_image(image, "cnn")
    _, member_inputs["resnet50"] = preprocess_image(image, "resnet50")

    member_scores = {
        "cnn": float(models["cnn"].predict(member_inputs["cnn"], verbose=0)[0][result_idx]),
        "resnet50": float(models["resnet50"].predict(member_inputs["resnet50"], verbose=0)[0][result_idx]),
    }
    best_member_key = max(member_scores, key=member_scores.get)
    best_model = models[best_member_key]
    conv_layer_name = get_last_conv_layer_name(best_model)
    if not conv_layer_name:
        return processed_img, None, None

    heatmap = make_gradcam_heatmap(member_inputs[best_member_key], best_model, conv_layer_name, result_idx)
    if heatmap is None:
        return processed_img, None, None

    colored_heatmap, overlay = overlay_heatmap_on_image(processed_img, heatmap)
    return processed_img, colored_heatmap, overlay, best_member_key


def get_last_conv_layer_name(loaded_model):
    if loaded_model.name == "resnet50_classifier":
        backbone = loaded_model.get_layer("resnet50")
        for layer in reversed(backbone.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                return layer.name
        return None

    for layer in reversed(loaded_model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    return None


def make_gradcam_heatmap(img_array, loaded_model, conv_layer_name, pred_index=None):
    if loaded_model.name == "resnet50_classifier":
        # ResNet50 is wrapped as a nested backbone model here; if Grad-CAM graph
        # construction is unstable for this saved model, fail gracefully.
        try:
            backbone = loaded_model.get_layer("resnet50")
            conv_layer = backbone.get_layer(conv_layer_name)
            grad_model = tf.keras.models.Model(
                inputs=backbone.inputs,
                outputs=[conv_layer.output, backbone.output],
            )

            classifier_head = loaded_model.layers[2:]
            with tf.GradientTape() as tape:
                conv_outputs, x = grad_model(img_array, training=False)
                tape.watch(conv_outputs)
                for layer in classifier_head:
                    x = layer(x, training=False)
                predictions = x
                if pred_index is None:
                    pred_index = tf.argmax(predictions[0])
                class_channel = predictions[:, pred_index]

            grads = tape.gradient(class_channel, conv_outputs)
            if grads is None:
                return None

            pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
            conv_outputs = conv_outputs[0]
            heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
            heatmap = tf.maximum(heatmap, 0)

            max_val = tf.reduce_max(heatmap)
            if float(max_val) == 0.0:
                return np.zeros(heatmap.shape, dtype=np.float32)

            return (heatmap / max_val).numpy()
        except Exception:
            return None

    conv_layer_index = next(
        (index for index, layer in enumerate(loaded_model.layers) if layer.name == conv_layer_name),
        None,
    )
    if conv_layer_index is None:
        return None

    conv_model = tf.keras.models.Model(
        inputs=loaded_model.inputs,
        outputs=loaded_model.layers[conv_layer_index].output,
    )
    classifier_layers = loaded_model.layers[conv_layer_index + 1 :]

    with tf.GradientTape() as tape:
        conv_outputs = conv_model(img_array, training=False)
        tape.watch(conv_outputs)
        x = conv_outputs
        for layer in classifier_layers:
            x = layer(x, training=False)
        predictions = x
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    if grads is None:
        return None

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0)

    max_val = tf.reduce_max(heatmap)
    if float(max_val) == 0.0:
        return np.zeros(heatmap.shape, dtype=np.float32)

    return (heatmap / max_val).numpy()


def overlay_heatmap_on_image(processed_img, heatmap, alpha=0.4):
    base_img = np.array(processed_img)
    heatmap = cv2.resize(heatmap, (base_img.shape[1], base_img.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    colored_heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    colored_heatmap = cv2.cvtColor(colored_heatmap, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(base_img, 1 - alpha, colored_heatmap, alpha, 0)
    return colored_heatmap, overlay


available_models = get_available_models()

st.sidebar.title("📊 Model Performance")

if not available_models:
    st.error(
        "No trained model files were found. Train at least one model first using "
        "`python src/train_model.py --model cnn` or `python src/train_model.py --model resnet50`."
    )
    st.stop()

if ENSEMBLE_MODEL_KEY not in available_models:
    st.error(
        "Ensemble mode needs both CNN and ResNet50 model files. Train/save both models first, then reopen the app."
    )
    st.stop()

selected_model_key = ENSEMBLE_MODEL_KEY
selected_config = available_models[selected_model_key]
st.sidebar.subheader("Prediction Mode")
st.sidebar.info(selected_config["label"])

accuracy_plot = resolve_existing_path(
    selected_config.get("accuracy_plot"),
    selected_config.get("legacy_accuracy_plot"),
)
confusion_matrix = resolve_existing_path(
    selected_config.get("confusion_matrix"),
    selected_config.get("legacy_confusion_matrix"),
)
classification_report = resolve_existing_path(
    selected_config.get("classification_report"),
    selected_config.get("legacy_classification_report"),
)

if accuracy_plot:
    st.sidebar.subheader("Training History")
    st.sidebar.image(accuracy_plot, caption=f"{selected_config['label']} Accuracy & Loss")
elif selected_model_key != ENSEMBLE_MODEL_KEY:
    st.sidebar.info("Accuracy plot not found for the selected model.")

if confusion_matrix:
    st.sidebar.subheader("Confusion Matrix")
    st.sidebar.image(confusion_matrix, caption=f"{selected_config['label']} Test Results")
else:
    st.sidebar.info("Confusion matrix not found for the selected model.")

if classification_report:
    st.sidebar.subheader("Detailed Accuracy Metrics")
    report_data = pd.read_csv(classification_report, index_col=0)
    st.sidebar.table(report_data.iloc[:-3, :3].style.format("{:.2f}"))
    st.sidebar.caption("Precision: How often the model is right when it predicts a class.")
    st.sidebar.caption("Recall: How many true cases from that class the model finds.")
else:
    st.sidebar.info("Classification report not found for the selected model.")

comparison_path = "outputs/model_comparison.csv"
if os.path.exists(comparison_path):
    comparison_df = pd.read_csv(comparison_path)
    comparison_df["model"] = comparison_df["model"].map(
        lambda value: MODEL_CONFIGS.get(value, {}).get("label", value)
    )
    st.sidebar.subheader("Model Comparison")
    st.sidebar.dataframe(comparison_df, use_container_width=True, hide_index=True)

try:
    loaded_models = load_selected_models(selected_model_key, available_models)
except Exception as error:
    st.error(f"Unable to load the selected model: {error}")
    st.stop()

st.title("🧠 MRI Brain Tumor Classification")
st.markdown("---")
st.write("Upload a brain MRI scan and compare how different models classify the tumor type.")
st.caption("Explainable AI enabled: Grad-CAM highlights the image regions that most influenced the prediction.")

uploaded_file = st.file_uploader("Choose an MRI image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded MRI Scan", use_container_width=True)

    if selected_model_key == ENSEMBLE_MODEL_KEY:
        processed_img = None
        img_reshape = None
    else:
        processed_img, img_reshape = preprocess_image(image, selected_model_key)

    if st.button("Run Diagnostic Analysis"):
        with st.spinner(f"{selected_config['label']} is analyzing the MRI..."):
            if selected_model_key == ENSEMBLE_MODEL_KEY:
                processed_img, ensemble_probs, member_predictions = predict_with_ensemble(image, loaded_models)
                result_idx = int(np.argmax(ensemble_probs))
                chart_data = {LABELS[i]: float(ensemble_probs[i]) for i in range(len(LABELS))}
                score_percent = float(ensemble_probs[result_idx]) * 100
            else:
                model = loaded_models[selected_model_key]
                raw_preds = model.predict(img_reshape, verbose=0)
                result_idx = int(np.argmax(raw_preds))
                chart_data = {LABELS[i]: float(raw_preds[0][i]) for i in range(len(LABELS))}
                score_percent = float(raw_preds[0][result_idx]) * 100

            st.markdown("---")
            st.subheader(f"Model Used: {selected_config['label']}")
            if LABELS[result_idx] == "No Tumor":
                st.success(f"### Result: {LABELS[result_idx]}")
            else:
                st.error(f"### Result: {LABELS[result_idx]} Detected")

            st.write(f"**Confidence:** {score_percent:.2f}%")
            st.progress(int(score_percent))

            st.write("### Probability Breakdown")
            st.bar_chart(chart_data)
            probability_df = pd.DataFrame(
                {
                    "Tumor Type": list(chart_data.keys()),
                    "Probability (%)": [round(value * 100, 2) for value in chart_data.values()],
                }
            ).sort_values("Probability (%)", ascending=False)
            st.dataframe(probability_df, use_container_width=True, hide_index=True)

            st.write("### Ensemble Member Predictions")
            member_chart = {
                name: float(np.max(probabilities))
                for name, probabilities in member_predictions.items()
            }
            st.bar_chart(member_chart)
            member_df = pd.DataFrame(
                {
                    "Model": list(member_chart.keys()),
                    "Top Confidence (%)": [round(value * 100, 2) for value in member_chart.values()],
                }
            ).sort_values("Top Confidence (%)", ascending=False)
            st.dataframe(member_df, use_container_width=True, hide_index=True)
            st.caption("The final ensemble prediction is computed by averaging the CNN and ResNet50 class probabilities.")
            gradcam_result = get_ensemble_gradcam(image, loaded_models, result_idx)
            if len(gradcam_result) == 4:
                _, colored_heatmap, overlay, best_member_key = gradcam_result
                member_label = MODEL_CONFIGS[best_member_key]["label"]
                st.write("### Explainable AI Heatmap")
                st.caption(f"Grad-CAM shown from the strongest contributing ensemble member: {member_label}.")
                col1, col2 = st.columns(2)
                with col1:
                    st.image(colored_heatmap, caption="Grad-CAM Heatmap", use_container_width=True)
                with col2:
                    st.image(overlay, caption="MRI with Highlighted Focus Regions", use_container_width=True)
            else:
                st.info("Grad-CAM is unavailable for this ensemble prediction, but the result is still valid.")
