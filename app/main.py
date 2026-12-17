"""MoodSync web app: read a mood from a face or a sentence, then find music for it.

``create_app`` takes its three parts as arguments so tests can pass fakes. Each part loads on its own: if the
face model (DeepFace + TensorFlow) is not installed, the text and search features still work and ``/health``
says which parts are up. When a mood cannot be read, the API returns an error with the reason; it never
substitutes a default mood.
"""
from __future__ import annotations

import base64
import binascii
import logging
import os
import tempfile
from typing import Any

from flask import Flask, jsonify, render_template, request

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_TEXT_CHARS = 2000
IMAGE_TIPS = {
    "formats": "JPG, PNG, BMP, WEBP, TIFF",
    "max_file_size": "10 MB",
    "recommended": "One clear, front-facing face in good light, at least 300x300 pixels",
}


def _load(name: str, factory):
    try:
        part = factory()
        logger.info("%s ready", name)
        return part
    except Exception as exc:  # a missing optional dependency should not stop the app
        logger.warning("%s unavailable: %s", name, exc)
        return None


def _default_text():
    from app.emotion.text_analyzer import TextEmotionAnalyzer
    return TextEmotionAnalyzer()


def _default_face():
    from app.emotion import facial_analyzer as fa

    if not fa.DEEPFACE_AVAILABLE:  # without the model it can only find faces, not read them
        raise RuntimeError(f"DeepFace not installed ({fa.DEEPFACE_ERROR}); see requirements-face.txt")
    return fa.FacialEmotionAnalyzer()


def _default_spotify():
    from app.spotify.client import SpotifyClient
    return SpotifyClient()


def create_app(text_analyzer: Any = None, facial_analyzer: Any = None, spotify: Any = None,
               load_defaults: bool = True) -> Flask:
    app = Flask(__name__)
    app.secret_key = os.getenv("SECRET_KEY") or os.urandom(32).hex()
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

    if load_defaults:
        text_analyzer = text_analyzer or _load("text analyzer", _default_text)
        facial_analyzer = facial_analyzer or _load("face analyzer", _default_face)
        spotify = spotify or _load("Spotify client", _default_spotify)

    def music_for(emotion: str) -> dict[str, Any]:
        if spotify is None or not getattr(spotify, "configured", False):
            return {"tracks": [], "music": "Spotify is not connected on this server, so no tracks were fetched."}
        return {"tracks": spotify.get_recommendations_by_emotion(emotion), "music": "spotify"}

    def respond(result: dict[str, Any]):
        if not result or not result.get("emotion") or result.get("success") is False:
            reason = (result or {}).get("error") or "No mood could be read from this input."
            return jsonify({"error": reason, "requirements": IMAGE_TIPS}), 422
        scores = {k: float(v) for k, v in (result.get("all_emotions") or {}).items()}
        if scores and max(scores.values()) <= 1.0:  # text model gives 0-1 probabilities; the UI shows percentages
            scores = {k: round(v * 100, 1) for k, v in scores.items()}
        body = {
            "emotion": result["emotion"],
            "confidence": float(result.get("confidence", 0.0)),
            "all_emotions": scores,
            "method": result.get("method", "model"),
        }
        body.update(music_for(result["emotion"]))
        return jsonify(body)

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.post("/analyze_text")
    def analyze_text():
        data = request.get_json(silent=True) or {}
        text = str(data.get("text", "")).strip()
        if not text:
            return jsonify({"error": "Please type a few words about how you feel."}), 400
        if len(text) > MAX_TEXT_CHARS:
            return jsonify({"error": f"Please keep it under {MAX_TEXT_CHARS} characters."}), 400
        if text_analyzer is None:
            return jsonify({"error": "Text analysis is not available on this server."}), 503
        return respond(text_analyzer.analyze_text_emotion(text))

    @app.post("/analyze_image")
    def analyze_image():
        upload = request.files.get("image")
        if upload is None or not upload.filename:
            return jsonify({"error": "No image provided", "requirements": IMAGE_TIPS}), 400
        ext = upload.filename.rsplit(".", 1)[-1].lower() if "." in upload.filename else ""
        if ext not in ALLOWED_EXTENSIONS:
            return jsonify({"error": f"Unsupported file type '.{ext}'", "requirements": IMAGE_TIPS}), 400
        if facial_analyzer is None:
            return jsonify({"error": "Face analysis is not available on this server. Try the text option."}), 503
        fd, path = tempfile.mkstemp(suffix=f".{ext}")
        os.close(fd)
        try:
            upload.save(path)
            return respond(facial_analyzer.detect_emotion_from_image(path))
        finally:
            try:
                os.unlink(path)
            except OSError:
                logger.warning("could not delete temp file %s", path)

    @app.post("/analyze_webcam")
    def analyze_webcam():
        data = request.get_json(silent=True) or {}
        image = str(data.get("image", ""))
        if "," not in image:
            return jsonify({"error": "No image data provided"}), 400
        try:
            raw = base64.b64decode(image.split(",", 1)[1], validate=True)
        except (binascii.Error, ValueError):
            return jsonify({"error": "Invalid image data"}), 400
        if facial_analyzer is None:
            return jsonify({"error": "Face analysis is not available on this server. Try the text option."}), 503
        import cv2
        import numpy as np

        frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify({"error": "Could not decode the camera frame"}), 400
        return respond(facial_analyzer.detect_emotion_from_frame(frame))

    @app.post("/search_music")
    def search_music():
        data = request.get_json(silent=True) or {}
        query = str(data.get("query", "")).strip()
        if not query:
            return jsonify({"error": "Empty search query"}), 400
        if spotify is None or not getattr(spotify, "configured", False):
            return jsonify({"error": "Spotify is not connected on this server."}), 503
        return jsonify({"tracks": spotify.search_tracks(query), "search_query": query})

    @app.get("/health")
    def health():
        parts = {
            "text_analyzer": text_analyzer is not None,
            "facial_analyzer": facial_analyzer is not None,
            "spotify": bool(spotify is not None and getattr(spotify, "configured", False)),
        }
        return jsonify({"status": "ok" if all(parts.values()) else "degraded", **parts})

    @app.errorhandler(413)
    def too_large(_):
        return jsonify({"error": "File is larger than 10 MB", "requirements": IMAGE_TIPS}), 413

    return app
