import os
import json
import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "pill_defect_FINAL_90.keras")
CONFIG_PATH = os.path.join(BASE_DIR, "model_config.json")
IMG_SIZE = 300
DEFAULT_THRESHOLD = 0.50
_model = None


def _read_config():
    config = {"threshold": DEFAULT_THRESHOLD, "defective_when_high": False}
    if os.path.isfile(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                config.update(loaded)
        except (OSError, ValueError, TypeError):
            pass
    try:
        config["threshold"] = float(config.get("threshold", DEFAULT_THRESHOLD))
    except (TypeError, ValueError):
        config["threshold"] = DEFAULT_THRESHOLD
    config["threshold"] = min(0.99, max(0.01, config["threshold"]))
    config["defective_when_high"] = bool(config.get("defective_when_high", False))
    return config


def load_model():
    global _model
    if _model is None:
        if not os.path.isfile(MODEL_PATH):
            raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")
        _model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        input_shape = _model.input_shape
        if len(input_shape) != 4 or tuple(input_shape[1:]) != (IMG_SIZE, IMG_SIZE, 3):
            raise ValueError(
                f"Model input shape is {input_shape}; expected (None, 300, 300, 3)."
            )
    return _model


def _preprocess(image_path):
    """Match the bundled model's RGB 300x300 input; model includes its own /255 rescaling."""
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image = image.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32)
    return array


def _format_prediction(score, config):
    # The model's single sigmoid output is interpreted using model_config.json.
    threshold = config["threshold"]
    high_is_defective = config["defective_when_high"]
    if high_is_defective:
        defect_probability = score
        normal_probability = 1.0 - score
        result = "Defective" if score >= threshold else "Normal"
    else:
        normal_probability = score
        defect_probability = 1.0 - score
        result = "Normal" if score >= threshold else "Defective"

    confidence = defect_probability if result == "Defective" else normal_probability
    return {
        "result": result,
        "confidence": round(float(confidence) * 100, 2),
        "normal_probability": round(float(normal_probability) * 100, 2),
        "defect_probability": round(float(defect_probability) * 100, 2),
        "score": round(float(score), 6),
        "threshold": threshold
    }


def raw_score(image_path):
    model = load_model()
    batch = np.expand_dims(_preprocess(image_path), axis=0)
    prediction = np.asarray(model.predict(batch, verbose=0)).reshape(-1)
    if prediction.size != 1:
        raise ValueError(f"Expected one sigmoid output, received {prediction.size} values.")
    return float(np.clip(prediction[0], 0.0, 1.0))


def predict_pill(image_path):
    return _format_prediction(raw_score(image_path), _read_config())


def predict_pill_batch(image_paths, batch_size=16):
    """Predict all paths in small batches; preserve an error result for unreadable files."""
    model = load_model()
    config = _read_config()
    outputs = []
    batch_size = max(1, int(batch_size))

    for start in range(0, len(image_paths), batch_size):
        chunk = image_paths[start:start + batch_size]
        valid_arrays, valid_positions = [], []
        chunk_results = [None] * len(chunk)

        for index, path in enumerate(chunk):
            try:
                valid_arrays.append(_preprocess(path))
                valid_positions.append(index)
            except Exception as exc:
                chunk_results[index] = exc

        if valid_arrays:
            batch = np.stack(valid_arrays, axis=0)
            raw_scores = np.asarray(model.predict(batch, verbose=0)).reshape(-1)
            if len(raw_scores) != len(valid_positions):
                raise ValueError("The model returned an unexpected number of predictions.")
            for position, score in zip(valid_positions, raw_scores):
                chunk_results[position] = _format_prediction(
                    float(np.clip(score, 0.0, 1.0)), config
                )
        outputs.extend(chunk_results)

    return outputs
