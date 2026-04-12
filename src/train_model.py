import argparse
import os
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import splitfolders
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet50_preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMAGE_SIZE = (224, 224)
NUM_CLASSES = 4
DEFAULT_BATCH_SIZE = 16
DEFAULT_EPOCHS = 12
FINE_TUNE_EPOCHS = 10
VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def copy_external_images_into_train(external_dir):
    if not external_dir or not os.path.exists(external_dir):
        return 0

    copied_count = 0
    for class_name in sorted(os.listdir(external_dir)):
        source_class_dir = os.path.join(external_dir, class_name)
        target_class_dir = os.path.join("data/processed/train", class_name)
        if not os.path.isdir(source_class_dir) or not os.path.isdir(target_class_dir):
            continue

        for file_name in sorted(os.listdir(source_class_dir)):
            _, extension = os.path.splitext(file_name)
            if extension.lower() not in VALID_IMAGE_EXTENSIONS:
                continue

            source_path = os.path.join(source_class_dir, file_name)
            target_name = f"external_{file_name}"
            target_path = os.path.join(target_class_dir, target_name)
            shutil.copy2(source_path, target_path)
            copied_count += 1

    return copied_count


def ensure_processed_data(external_dir=None, refresh_processed=False):
    if refresh_processed and os.path.exists("data/processed"):
        shutil.rmtree("data/processed")

    if not os.path.exists("data/processed"):
        splitfolders.ratio(
            "data/raw/Training",
            output="data/processed",
            seed=1337,
            ratio=(0.7, 0.2, 0.1),
        )

    copied_count = copy_external_images_into_train(external_dir)
    if copied_count:
        print(f"✅ Added {copied_count} external images into the training split from {external_dir}")


def build_data_generators(batch_size, model_name):
    if model_name == "resnet50":
        train_datagen = ImageDataGenerator(
            preprocessing_function=resnet50_preprocess_input,
            rotation_range=20,
            zoom_range=0.15,
            width_shift_range=0.08,
            height_shift_range=0.08,
            shear_range=0.1,
            brightness_range=(0.85, 1.15),
            horizontal_flip=True,
        )
        eval_datagen = ImageDataGenerator(preprocessing_function=resnet50_preprocess_input)
    else:
        train_datagen = ImageDataGenerator(
            rescale=1.0 / 255,
            rotation_range=15,
            zoom_range=0.1,
            width_shift_range=0.05,
            height_shift_range=0.05,
            brightness_range=(0.9, 1.1),
            horizontal_flip=True,
        )
        eval_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_gen = train_datagen.flow_from_directory(
        "data/processed/train",
        target_size=IMAGE_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
    )
    val_gen = eval_datagen.flow_from_directory(
        "data/processed/val",
        target_size=IMAGE_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
    )
    test_gen = eval_datagen.flow_from_directory(
        "data/processed/test",
        target_size=IMAGE_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )
    return train_gen, val_gen, test_gen


def build_cnn_model():
    model = models.Sequential(
        [
            layers.Input(shape=(224, 224, 3)),
            layers.Conv2D(32, (3, 3), activation="relu"),
            layers.MaxPooling2D(2, 2),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.MaxPooling2D(2, 2),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(NUM_CLASSES, activation="softmax"),
        ],
        name="cnn_classifier",
    )
    return model


def build_resnet50_model():
    base_model = ResNet50(
        include_top=False,
        weights="imagenet",
        input_shape=(224, 224, 3),
    )
    base_model.trainable = False

    inputs = layers.Input(shape=(224, 224, 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name="resnet50_classifier")
    return model


def get_model(model_name):
    if model_name == "cnn":
        return build_cnn_model()
    if model_name == "resnet50":
        return build_resnet50_model()
    raise ValueError(f"Unsupported model: {model_name}")


def save_training_plot(history, model_name):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history["accuracy"], label="Train Accuracy")
    axes[0].plot(history.history["val_accuracy"], label="Validation Accuracy")
    axes[0].set_title(f"{model_name.upper()} Accuracy")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="Train Loss")
    axes[1].plot(history.history["val_loss"], label="Validation Loss")
    axes[1].set_title(f"{model_name.upper()} Loss")
    axes[1].legend()

    fig.tight_layout()
    output_path = f"outputs/accuracy_{model_name}.png"
    fig.savefig(output_path)
    plt.close(fig)

    if model_name == "cnn":
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(history.history["accuracy"], label="Train Accuracy")
        axes[0].plot(history.history["val_accuracy"], label="Validation Accuracy")
        axes[0].legend()
        axes[1].plot(history.history["loss"], label="Train Loss")
        axes[1].plot(history.history["val_loss"], label="Validation Loss")
        axes[1].legend()
        fig.tight_layout()
        fig.savefig("outputs/accuracy.png")
        plt.close(fig)


def save_evaluation_outputs(model, test_gen, model_name):
    predictions = model.predict(test_gen)
    predicted_classes = np.argmax(predictions, axis=1)
    true_classes = test_gen.classes
    class_names = list(test_gen.class_indices.keys())

    cm = confusion_matrix(true_classes, predicted_classes)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=class_names, yticklabels=class_names, cmap="Blues")
    plt.title(f"{model_name.upper()} Confusion Matrix")
    plt.tight_layout()
    plt.savefig(f"outputs/confusion_matrix_{model_name}.png")
    plt.close()

    report = classification_report(
        true_classes,
        predicted_classes,
        target_names=class_names,
        output_dict=True,
    )
    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(f"outputs/classification_report_{model_name}.csv")

    if model_name == "cnn":
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", xticklabels=class_names, yticklabels=class_names, cmap="Blues")
        plt.tight_layout()
        plt.savefig("outputs/confusion_matrix.png")
        plt.close()
        report_df.to_csv("outputs/classification_report.csv")

    accuracy = float(np.mean(predicted_classes == true_classes))
    precision = float(report_df.loc["weighted avg", "precision"])
    recall = float(report_df.loc["weighted avg", "recall"])
    f1_score = float(report_df.loc["weighted avg", "f1-score"])
    return {
        "model": model_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
    }


def save_ensemble_outputs(cnn_model, resnet_model, batch_size):
    _, _, cnn_test_gen = build_data_generators(batch_size, "cnn")
    _, _, resnet_test_gen = build_data_generators(batch_size, "resnet50")

    cnn_predictions = cnn_model.predict(cnn_test_gen)
    cnn_test_gen.reset()
    resnet_predictions = resnet_model.predict(resnet_test_gen)
    resnet_test_gen.reset()

    ensemble_predictions = (cnn_predictions + resnet_predictions) / 2.0
    predicted_classes = np.argmax(ensemble_predictions, axis=1)
    true_classes = cnn_test_gen.classes
    class_names = list(cnn_test_gen.class_indices.keys())

    cm = confusion_matrix(true_classes, predicted_classes)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=class_names, yticklabels=class_names, cmap="Blues")
    plt.title("ENSEMBLE Confusion Matrix")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix_ensemble.png")
    plt.close()

    report = classification_report(
        true_classes,
        predicted_classes,
        target_names=class_names,
        output_dict=True,
    )
    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv("outputs/classification_report_ensemble.csv")

    accuracy = float(np.mean(predicted_classes == true_classes))
    precision = float(report_df.loc["weighted avg", "precision"])
    recall = float(report_df.loc["weighted avg", "recall"])
    f1_score = float(report_df.loc["weighted avg", "f1-score"])

    return {
        "model": "ensemble",
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
    }


def fine_tune_resnet50(model, train_gen, val_gen):
    base_model = model.get_layer("resnet50")
    base_model.trainable = True

    for layer in base_model.layers[:-60]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )

    fine_tune_history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=FINE_TUNE_EPOCHS,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=3,
                restore_best_weights=True,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.3,
                patience=2,
                min_lr=1e-7,
                verbose=1,
            ),
        ],
    )
    return fine_tune_history


def combine_histories(initial_history, fine_tune_history):
    combined_history = {}
    for key, values in initial_history.history.items():
        combined_history[key] = list(values) + list(fine_tune_history.history.get(key, []))
    history_wrapper = type("HistoryWrapper", (), {})()
    history_wrapper.history = combined_history
    return history_wrapper


def train_and_save_model(model_name, epochs, batch_size):
    train_gen, val_gen, test_gen = build_data_generators(batch_size, model_name)
    model = get_model(model_name)
    learning_rate = 3e-4 if model_name == "resnet50" else 1e-3
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05 if model_name == "resnet50" else 0.0),
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    initial_history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        callbacks=callbacks,
    )

    history = initial_history
    if model_name == "resnet50":
        fine_tune_history = fine_tune_resnet50(model, train_gen, val_gen)
        history = combine_histories(initial_history, fine_tune_history)

    model.save(f"models/{model_name}_brain_tumor_model.h5")
    if model_name == "cnn":
        model.save("models/brain_tumor_model.h5")

    save_training_plot(history, model_name)
    test_gen.reset()
    metrics = save_evaluation_outputs(model, test_gen, model_name)
    print(f"✅ {model_name.upper()} training complete. Model and metrics saved.")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train MRI brain tumor classifiers.")
    parser.add_argument(
        "--model",
        choices=["cnn", "resnet50", "all"],
        default="all",
        help="Which model to train.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Batch size for training.",
    )
    parser.add_argument(
        "--external-dir",
        default="data/raw/external",
        help="Optional folder of external screenshot/downloaded MRI images organized by class name.",
    )
    parser.add_argument(
        "--refresh-processed",
        action="store_true",
        help="Rebuild data/processed from data/raw/Training before training.",
    )
    args = parser.parse_args()

    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    ensure_processed_data(external_dir=args.external_dir, refresh_processed=args.refresh_processed)
    model_names = ["cnn", "resnet50"] if args.model == "all" else [args.model]
    comparison_rows = []

    for model_name in model_names:
        metrics = train_and_save_model(model_name, args.epochs, args.batch_size)
        comparison_rows.append(metrics)

    if "cnn" in model_names and "resnet50" in model_names:
        cnn_model = tf.keras.models.load_model("models/cnn_brain_tumor_model.h5")
        resnet_model = tf.keras.models.load_model("models/resnet50_brain_tumor_model.h5")
        comparison_rows.append(save_ensemble_outputs(cnn_model, resnet_model, args.batch_size))

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv("outputs/model_comparison.csv", index=False)
    print("✅ Model comparison report saved to outputs/model_comparison.csv")


if __name__ == "__main__":
    main()
