import streamlit as st
import os
import pandas as pd
import tensorflow as tf
from PIL import Image, ImageOps
import numpy as np
import cv2

# 1. Page Configuration
st.set_page_config(
    page_title="Brain Tumor Detector AI",
    page_icon="🧠",
    layout="centered"
)

# 2. Sidebar - Model Performance Metrics
st.sidebar.title("📊 Model Performance")

# Check if the accuracy plot exists
if os.path.exists('outputs/accuracy.png'):
    st.sidebar.subheader("Training History")
    st.sidebar.image('outputs/accuracy.png', caption="Accuracy & Loss Over Time")
else:
    st.sidebar.info("Accuracy plot not found in /outputs")

# Check if the confusion matrix exists
if os.path.exists('outputs/confusion_matrix.png'):
    st.sidebar.subheader("Confusion Matrix")
    st.sidebar.image('outputs/confusion_matrix.png', caption="Detailed Test Results")
else:
    st.sidebar.info("Confusion matrix not found in /outputs")

# Check if the classification report (Table) exists
if os.path.exists('outputs/classification_report.csv'):
    st.sidebar.subheader("Detailed Accuracy Metrics")
    report_data = pd.read_csv('outputs/classification_report.csv', index_col=0)
    
    # Display the table (excluding the average rows at the bottom)
    st.sidebar.table(report_data.iloc[:-3, :3].style.format("{:.2f}"))
    
    st.sidebar.caption("Precision: How often it's right when it predicts this.")
    st.sidebar.caption("Recall: How many of the actual tumors it found.")

# 3. Load the trained model
@st.cache_resource
def load_my_model():
    try:
        model_path = 'models/brain_tumor_model.h5'
        if not os.path.exists(model_path):
            st.error("Model file not found at models/brain_tumor_model.h5. Train or download the model first.")
            return None

        with open(model_path, 'rb') as model_file:
            header = model_file.read(64)

        if header.startswith(b'version https://git-lfs.github.com/spec'):
            st.error(
                "The file in models/brain_tumor_model.h5 is a Git LFS pointer, not the real model. "
                "Download the actual LFS files or retrain the model before running the app."
            )
            return None

        model = tf.keras.models.load_model('models/brain_tumor_model.h5')
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}. Did you run train_model.py?")
        return None

model = load_my_model()

# 4. Define Labels
labels = ['Glioma Tumor', 'Meningioma Tumor', 'No Tumor', 'Pituitary Tumor']


def preprocess_image(image):
    size = (224, 224)
    processed_img = ImageOps.fit(image, size, Image.Resampling.LANCZOS).convert('RGB')
    img_array = np.asarray(processed_img, dtype=np.float32) / 255.0
    return processed_img, img_array[np.newaxis, ...]


def get_last_conv_layer_name(loaded_model):
    for layer in reversed(loaded_model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    return None


def make_gradcam_heatmap(img_array, loaded_model, conv_layer_name, pred_index=None):
    conv_layer_index = next(
        (index for index, layer in enumerate(loaded_model.layers) if layer.name == conv_layer_name),
        None
    )
    if conv_layer_index is None:
        return None

    conv_model = tf.keras.models.Model(
        inputs=loaded_model.inputs,
        outputs=loaded_model.layers[conv_layer_index].output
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

# 5. User Interface
st.title("🧠 MRI Brain Tumor Classification")
st.markdown("---")
st.write("Upload a brain MRI scan and the AI will analyze it for potential tumor types.")
st.caption("Explainable AI enabled: the app can highlight image regions that most influenced the prediction using Grad-CAM.")

uploaded_file = st.file_uploader("Choose an MRI image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded MRI Scan', use_container_width=True)
   
    # Preprocessing
    processed_img, img_reshape = preprocess_image(image)

    # 6. Prediction Button
    if st.button('Run Diagnostic Analysis'):
        if model is not None:
            with st.spinner('AI is analyzing...'):
                raw_preds = model.predict(img_reshape)

                result_idx = np.argmax(raw_preds)
                chart_data = {labels[i]: float(raw_preds[0][i]) for i in range(len(labels))}
                score_percent = float(raw_preds[0][result_idx]) * 100

                # 7. Display Results
                st.markdown("---")
                if labels[result_idx] == 'No Tumor':
                    st.success(f"### Result: {labels[result_idx]}")
                else:
                    st.error(f"### Result: {labels[result_idx]} Detected")
                    
                st.write(f"**AI Confidence Level:** {score_percent:.2f}%")
                st.progress(int(score_percent))

                st.write("### Probability Breakdown")
                st.bar_chart(chart_data)

                conv_layer_name = get_last_conv_layer_name(model)
                if conv_layer_name:
                    heatmap = make_gradcam_heatmap(img_reshape, model, conv_layer_name, result_idx)
                    if heatmap is not None:
                        colored_heatmap, overlay = overlay_heatmap_on_image(processed_img, heatmap)

                        st.write("### Explainable AI Heatmap")
                        st.caption("Red and yellow regions indicate the areas that influenced the prediction the most.")
                        col1, col2 = st.columns(2)
                        with col1:
                            st.image(colored_heatmap, caption='Grad-CAM Heatmap', use_container_width=True)
                        with col2:
                            st.image(overlay, caption='MRI with Highlighted Focus Regions', use_container_width=True)
                    else:
                        st.info("Grad-CAM could not compute gradients for this saved model, so the heatmap is unavailable.")
                else:
                    st.info("Grad-CAM visualization is unavailable because no convolution layer was found in the model.")
        else:
            st.warning("Model not loaded. Please check your models folder.")
            
