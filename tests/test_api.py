import base64
import io

import cv2
import numpy as np
import pytest

from app.main import create_app

TRACK = {"id": "t1", "name": "Song", "artists": ["A"], "album": "B", "preview_url": None,
         "external_url": "https://open.spotify.com/track/t1", "album_image": None}


class FakeText:
    def analyze_text_emotion(self, text):
        return {"emotion": "happy", "confidence": 0.9, "all_emotions": {"happy": 0.9}, "method": "model"}


class FakeFace:
    def __init__(self, result):
        self.result = result
        self.seen = None

    def detect_emotion_from_image(self, path):
        self.seen = path
        return self.result

    def detect_emotion_from_frame(self, frame):
        self.seen = frame.shape
        return self.result


class FakeSpotify:
    configured = True

    def get_recommendations_by_emotion(self, emotion, limit=12):
        return [dict(TRACK, name=f"{emotion} song")]

    def search_tracks(self, query, limit=12):
        return [TRACK]


FACE_OK = {"success": True, "emotion": "sad", "confidence": 0.7, "all_emotions": {"sad": 70.0}, "method": "deepface"}
FACE_NONE = {"success": False, "error": "No faces detected"}


def client(text=None, face=None, spotify=None):
    return create_app(text_analyzer=text, facial_analyzer=face, spotify=spotify, load_defaults=False).test_client()


def png_bytes():
    ok, buf = cv2.imencode(".png", np.full((40, 40, 3), 200, dtype=np.uint8))
    assert ok
    return buf.tobytes()


def test_text_returns_mood_and_tracks():
    r = client(FakeText(), spotify=FakeSpotify()).post("/analyze_text", json={"text": "great day"})
    assert r.status_code == 200
    body = r.get_json()
    assert body["emotion"] == "happy" and body["music"] == "spotify"
    assert body["all_emotions"] == {"happy": 90.0}  # probabilities shown as percentages
    assert body["tracks"][0]["name"] == "happy song"


@pytest.mark.parametrize("payload, code", [({}, 400), ({"text": "   "}, 400), ({"text": "x" * 2001}, 400)])
def test_text_rejects_bad_input(payload, code):
    assert client(FakeText()).post("/analyze_text", json=payload).status_code == code


def test_text_without_spotify_says_so_instead_of_inventing_tracks():
    body = client(FakeText()).post("/analyze_text", json={"text": "hi"}).get_json()
    assert body["tracks"] == [] and "not connected" in body["music"]


def test_image_upload_success_and_temp_file_removed():
    face = FakeFace(FACE_OK)
    r = client(face=face, spotify=FakeSpotify()).post(
        "/analyze_image", data={"image": (io.BytesIO(png_bytes()), "me.png")}, content_type="multipart/form-data")
    assert r.status_code == 200 and r.get_json()["emotion"] == "sad"
    import os
    assert face.seen and not os.path.exists(face.seen)


def test_image_with_no_face_is_an_error_not_a_default_mood():
    r = client(face=FakeFace(FACE_NONE)).post(
        "/analyze_image", data={"image": (io.BytesIO(png_bytes()), "me.png")}, content_type="multipart/form-data")
    assert r.status_code == 422
    assert r.get_json()["error"] == "No faces detected"


def test_image_rejects_wrong_type_and_missing_file():
    c = client(face=FakeFace(FACE_OK))
    assert c.post("/analyze_image", data={"image": (io.BytesIO(b"x"), "a.exe")},
                  content_type="multipart/form-data").status_code == 400
    assert c.post("/analyze_image", data={}, content_type="multipart/form-data").status_code == 400


def test_image_too_large():
    big = io.BytesIO(b"0" * (10 * 1024 * 1024 + 1))
    r = client(face=FakeFace(FACE_OK)).post("/analyze_image", data={"image": (big, "a.png")},
                                            content_type="multipart/form-data")
    assert r.status_code == 413


def test_face_features_report_unavailable_when_model_missing():
    c = client(text=FakeText())
    r = c.post("/analyze_image", data={"image": (io.BytesIO(png_bytes()), "me.png")},
               content_type="multipart/form-data")
    assert r.status_code == 503


def test_webcam_frame_decoded_and_analysed():
    face = FakeFace(FACE_OK)
    data_url = "data:image/png;base64," + base64.b64encode(png_bytes()).decode()
    r = client(face=face, spotify=FakeSpotify()).post("/analyze_webcam", json={"image": data_url})
    assert r.status_code == 200 and face.seen == (40, 40, 3)


@pytest.mark.parametrize("image", ["", "nocomma", "data:image/png;base64,@@@"])
def test_webcam_rejects_bad_data(image):
    assert client(face=FakeFace(FACE_OK)).post("/analyze_webcam", json={"image": image}).status_code == 400


def test_search():
    c = client(spotify=FakeSpotify())
    assert c.post("/search_music", json={"query": "lofi"}).get_json()["tracks"] == [TRACK]
    assert c.post("/search_music", json={"query": " "}).status_code == 400
    assert client().post("/search_music", json={"query": "lofi"}).status_code == 503


def test_health_reports_each_part():
    assert client(FakeText()).get("/health").get_json() == {
        "status": "degraded", "text_analyzer": True, "facial_analyzer": False, "spotify": False}
    full = client(FakeText(), FakeFace(FACE_OK), FakeSpotify()).get("/health").get_json()
    assert full["status"] == "ok"


def test_debug_endpoint_removed():
    assert client().get("/debug").status_code == 404


def test_face_part_not_loaded_without_deepface(monkeypatch):
    import app.emotion.facial_analyzer as fa
    from app import main

    monkeypatch.setattr(fa, "DEEPFACE_AVAILABLE", False)
    assert main._load("face analyzer", main._default_face) is None
