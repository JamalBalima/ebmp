"""Inference pipeline for the Expression Analysis page (pipe-and-filter).

decode frame -> detect + align face -> preprocess (same as training) -> classify (one batch)
-> calibrate -> vote across frames -> uncertainty gate.
The model is loaded ONCE when the service is created, not per request.
"""
import base64
import json
import math
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# Core categories of the emotion wheel that a camera can see (Phase 2).
CORE_OF = {"angry": "anger", "disgust": "anger", "fear": "fear", "happy": "joy",
           "neutral": "neutral", "sad": "sadness", "surprise": "surprise"}


class NoFaceError(Exception):
    pass


def _load_keras_model(path):
    """TF 2.8 (the course venv) loads the .h5 with tf.keras; TF >= 2.16 needs tf_keras."""
    try:
        import tensorflow as tf
        return tf.keras.models.load_model(path, compile=False)
    except Exception:
        import tf_keras  # legacy Keras 2 for newer TensorFlow
        return tf_keras.models.load_model(path, compile=False)


# ---- face detectors (Strategy: chosen in model_card.json) -------------------
class HaarDetector:
    name = "haar"

    def __init__(self):
        if not hasattr(cv2, "CascadeClassifier"):
            raise RuntimeError("This OpenCV (%s) has no CascadeClassifier; OpenCV 5 moved it to the "
                               "contrib package. Run: pip install \"opencv-python<5\"" % cv2.__version__)
        self.c = cv2.CascadeClassifier(os.path.join(ROOT, "haarcascade_frontalface_default.xml"))
        if self.c.empty():
            raise RuntimeError("haarcascade_frontalface_default.xml could not be loaded")

    def detect(self, img):
        """Returns (grey face crop, box) for the largest face, or raises NoFaceError."""
        grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = self.c.detectMultiScale(grey, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
        if len(faces) == 0:
            raise NoFaceError()
        x, y, w, h = [int(v) for v in max(faces, key=lambda f: f[2] * f[3])]
        return grey[y:y + h, x:x + w], (x, y, w, h)


class YuNetDetector:
    """CNN face detector (OpenCV FaceDetectorYN) with eye landmarks used to level the face."""
    name = "yunet"

    def __init__(self, model_path, score_threshold=0.7):
        if not hasattr(cv2, "FaceDetectorYN"):
            raise RuntimeError("This OpenCV has no FaceDetectorYN")
        if not os.path.exists(model_path):
            raise RuntimeError("YuNet model not found: %s" % model_path)
        self.d = cv2.FaceDetectorYN.create(model_path, "", (320, 320), score_threshold, 0.3, 5000)

    def detect(self, img):
        h, w = img.shape[:2]
        self.d.setInputSize((w, h))
        _, faces = self.d.detect(img)
        if faces is None or len(faces) == 0:
            raise NoFaceError()
        f = max(faces, key=lambda r: r[2] * r[3])
        x, y, bw, bh = [int(round(v)) for v in f[:4]]
        x, y = max(x, 0), max(y, 0)
        bw, bh = min(bw, w - x), min(bh, h - y)
        if bw < 24 or bh < 24:
            raise NoFaceError()
        grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # Align: rotate so the eyes are level (landmarks 4-7 = right eye x,y, left eye x,y).
        rx, ry, lx, ly = f[4], f[5], f[6], f[7]
        angle = math.degrees(math.atan2(ly - ry, lx - rx))
        if abs(angle) > 2:
            M = cv2.getRotationMatrix2D((float((rx + lx) / 2), float((ry + ly) / 2)), angle, 1.0)
            grey = cv2.warpAffine(grey, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return grey[y:y + bh, x:x + bw], (x, y, bw, bh)


def make_detector(cfg):
    cfg = cfg or {}
    if cfg.get("type") == "yunet":
        try:
            return YuNetDetector(os.path.join(ROOT, cfg["model"]), float(cfg.get("score_threshold", 0.7)))
        except Exception:
            if cfg.get("fallback") != "haar":
                raise
    return HaarDetector()


class EmotionService:
    def __init__(self, card_path=os.path.join(HERE, "model_card.json")):
        with open(card_path, encoding="utf-8") as f:
            self.card = json.load(f)
        self.labels = self.card.get("labels") or []
        self.temperature = float(self.card.get("temperature", 1.0))
        self.threshold = float(self.card.get("not_sure_threshold", 0.55))
        self.size = tuple(self.card["input"]["size"])
        self.model = _load_keras_model(os.path.join(ROOT, self.card["model_file"]))
        # AC2: the label map must travel with the model and match its output.
        n_out = int(self.model.output_shape[-1])
        if len(self.labels) != n_out or len(set(self.labels)) != n_out:
            raise RuntimeError("Model card has %d labels but the model has %d outputs; refusing to load"
                               % (len(self.labels), n_out))
        self.detector = make_detector(self.card.get("face_detector"))

    # ---- filters -------------------------------------------------------
    @staticmethod
    def decode(data_url):
        raw = data_url.split(",", 1)[1] if "," in data_url else data_url
        buf = np.frombuffer(base64.b64decode(raw), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not read the image.")
        return img  # stays in memory; never written to disk

    def preprocess(self, face_grey):
        """Training saw 48x48 grey faces enlarged to 224x224 RGB, so grey is copied to 3 channels."""
        face = cv2.resize(face_grey, self.size, interpolation=cv2.INTER_LINEAR)
        return np.repeat(face[:, :, None], 3, axis=2).astype("float32") / 255.0

    def classify(self, batch):
        """One forward pass for all frames of a scan (much faster than one call per frame)."""
        return np.asarray(self.model.predict(batch, verbose=0), dtype="float64")

    def calibrate(self, probs):
        logits = np.log(np.clip(probs, 1e-9, 1.0)) / self.temperature
        e = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)

    # ---- whole pipeline ------------------------------------------------
    def analyse(self, frames):
        """frames: list of data URLs. Votes by averaging calibrated probabilities over frames with a face."""
        faces, box, size = [], None, None
        for f in frames:
            img = self.decode(f)
            try:
                crop, b = self.detector.detect(img)
            except NoFaceError:
                continue
            faces.append(self.preprocess(crop))
            box, size = b, img.shape[1::-1]
        if not faces:
            raise NoFaceError()
        p = self.calibrate(self.classify(np.stack(faces))).mean(axis=0)
        order = np.argsort(p)[::-1]
        top = self.labels[order[0]]
        conf = float(p[order[0]])
        return {
            "probabilities": {l: round(float(v), 4) for l, v in zip(self.labels, p)},
            "top": top,
            "category": CORE_OF.get(top, top),
            "confidence": round(conf, 4),
            "runner_up": self.labels[order[1]],
            "not_sure": conf < self.threshold,
            "face_box": box, "image_size": size,
            "frames_used": len(faces), "frames_sent": len(frames),
            "detector": self.detector.name,
        }
