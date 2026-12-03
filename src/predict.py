"""Inference helpers: face detection, preprocessing, emotion prediction, drawing."""
import warnings
from functools import lru_cache

import cv2
import numpy as np

from pathlib import Path

from .config import CLASSES, IMG_SIZE, MODEL_PATH, MODELS_DIR

# BGR colours for each emotion (used when drawing boxes)
COLORS = {"angry": (60, 60, 230), "disgust": (60, 160, 60), "fear": (200, 90, 160),
          "happy": (60, 200, 240), "neutral": (190, 190, 190), "sad": (230, 140, 60),
          "surprise": (250, 200, 60)}


@lru_cache(maxsize=2)
def load_model(path=None):
    from tensorflow import keras
    return keras.models.load_model(str(path or MODEL_PATH), compile=False)


CASCADE_NAME = "haarcascade_frontalface_default.xml"


@lru_cache(maxsize=1)
def _face_detector():
    """Load the Haar-cascade face detector, or return None if it is unavailable.

    Looks for the cascade file bundled in models/ first (some OpenCV 5 wheels do not ship it),
    then in OpenCV's own data folder.
    """
    if not hasattr(cv2, "CascadeClassifier"):
        return None
    candidates = [Path(MODELS_DIR) / CASCADE_NAME]
    if hasattr(cv2, "data"):
        candidates.append(Path(cv2.data.haarcascades) / CASCADE_NAME)
    for path in candidates:
        if path.exists():
            det = cv2.CascadeClassifier(str(path))
            if not det.empty():
                return det
    return None


def detect_faces(gray, scale_factor=1.1, min_neighbors=5, min_size=(40, 40)):
    """Return a list of (x, y, w, h) face boxes."""
    det = _face_detector()
    if det is None:
        warnings.warn(f"Face detector unavailable (could not load {CASCADE_NAME}); "
                      "treating the whole image as a face crop.")
        return []
    faces = det.detectMultiScale(
        gray, scaleFactor=scale_factor, minNeighbors=min_neighbors, minSize=min_size)
    return [tuple(int(v) for v in f) for f in faces]


def preprocess_face(gray_face):
    """Crop (grayscale) -> (48, 48, 1) float32 array in the 0-255 range."""
    face = cv2.resize(gray_face, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return face.astype("float32")[..., None]


def predict_faces(model, gray_faces):
    """Batch-predict a list of grayscale face crops -> (N, 7) probability array."""
    if not gray_faces:
        return np.zeros((0, len(CLASSES)), dtype="float32")
    batch = np.stack([preprocess_face(f) for f in gray_faces])
    return model.predict(batch, verbose=0)


def analyze_image(bgr, model=None, min_neighbors=5, whole_image_fallback=True):
    """Detect faces in a BGR image and classify each one.

    Returns a list of dicts: {"box": (x, y, w, h), "label": str, "confidence": float,
    "probs": {emotion: prob}}. If no face is found and `whole_image_fallback` is true,
    the whole image is treated as one face crop (handy for already-cropped inputs such
    as the FER dataset images).
    """
    model = model or load_model()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    boxes = detect_faces(gray, min_neighbors=min_neighbors)
    if not boxes and whole_image_fallback:
        h, w = gray.shape[:2]
        boxes = [(0, 0, w, h)]
    crops = [gray[y:y + h, x:x + w] for x, y, w, h in boxes]
    probs = predict_faces(model, crops)
    results = []
    for box, p in zip(boxes, probs):
        i = int(np.argmax(p))
        results.append({"box": box, "label": CLASSES[i], "confidence": float(p[i]),
                        "probs": {c: float(v) for c, v in zip(CLASSES, p)}})
    return results


def draw_results(bgr, results):
    """Return a copy of the image with boxes and labels drawn on it."""
    out = bgr.copy()
    scale = max(0.5, min(out.shape[:2]) / 600)
    thick = max(1, int(round(scale * 2)))
    for r in results:
        x, y, w, h = r["box"]
        color = COLORS[r["label"]]
        cv2.rectangle(out, (x, y), (x + w, y + h), color, thick)
        text = f'{r["label"]} {r["confidence"] * 100:.0f}%'
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        ty = y - 6 if y - th - 10 > 0 else y + h + th + 6
        cv2.rectangle(out, (x, ty - th - 4), (x + tw + 6, ty + 4), color, -1)
        cv2.putText(out, text, (x + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (0, 0, 0), thick, cv2.LINE_AA)
    return out
