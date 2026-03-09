import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

# =========================
# Config
# =========================
IMG_SIZE = 128
MODEL_PATH = Path("model/plant_disease_from_root_images.keras")
CLASSES_PATH = Path("model/plant_classes.json")
TEST_IMAGE_PATH = Path("test_image.jpg")  # change this to your image path


def load_model_and_classes():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not CLASSES_PATH.exists():
        raise FileNotFoundError(f"Class file not found: {CLASSES_PATH}")

    model = tf.keras.models.load_model(MODEL_PATH)

    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    return model, class_names


def preprocess_image(image_path: Path) -> np.ndarray:
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    img = Image.open(image_path).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))

    img_array = np.array(img, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def predict_image(model, class_names, image_path: Path):
    img_array = preprocess_image(image_path)
    preds = model.predict(img_array, verbose=0)[0]

    pred_idx = int(np.argmax(preds))
    confidence = float(np.max(preds))

    top3_idx = np.argsort(preds)[::-1][:3]
    top3 = [(class_names[int(i)], float(preds[int(i)])) for i in top3_idx]

    return class_names[pred_idx], confidence, top3


def main():
    try:
        model, class_names = load_model_and_classes()
        predicted_class, confidence, top3 = predict_image(model, class_names, TEST_IMAGE_PATH)

        print(f"\nImage: {TEST_IMAGE_PATH}")
        print(f"Predicted class: {predicted_class}")
        print(f"Confidence: {confidence:.4f}")
        print("\nTop 3 predictions:")
        for label, score in top3:
            print(f"  {label}: {score:.4f}")

    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()