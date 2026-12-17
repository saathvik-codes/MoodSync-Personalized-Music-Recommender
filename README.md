# MoodSync

[![CI](https://github.com/saathvik-codes/MoodSync-Personalized-Music-Recommender/actions/workflows/ci.yml/badge.svg)](https://github.com/saathvik-codes/MoodSync-Personalized-Music-Recommender/actions/workflows/ci.yml)

Tell MoodSync how you feel, in a sentence or with a photo, and it finds music on Spotify that fits the mood.

- **Text:** a classifier trained on 58k labelled Reddit comments reads one of seven moods
  (happy, sad, angry, fear, surprise, disgust, neutral) and shows how sure it is.
- **Face:** an uploaded photo or a webcam frame is read with DeepFace (optional install).
- **Music:** each mood becomes a set of Spotify searches; results are pooled, capped at two tracks per artist,
  and shuffled so a second visit is not a repeat.

When a mood cannot be read (no face in the photo, the face model not installed, Spotify not connected), the app
says so. It never falls back to a made-up mood or placeholder songs.

## How well the text model works

Trained by [`scripts/train_text_model.py`](scripts/train_text_model.py) on
[GoEmotions](https://github.com/google-research/google-research/tree/master/goemotions) (Demszky et al., 2020,
Apache-2.0). Its 27 emotions are grouped into the seven moods using Google's published Ekman mapping. Comments that
map to more than one mood are left out (3,855 of 43,410 in train). The regularisation strength was picked on the dev
split; the test split was scored once. All figures come from
[`docs/text_model_metrics.json`](docs/text_model_metrics.json).

| Model (same 4,968 test comments) | Accuracy | Macro-F1 |
|---|---|---|
| Always answer the most common mood | 37.5% | 0.078 |
| The model this app used before (16 hand-written sentences) | 38.0% | 0.163 |
| **Now: TF-IDF words + characters, logistic regression** | **64.8%** | **0.591** |

| Mood | Precision | Recall | F1 | Test comments |
|---|---|---|---|---|
| happy | 0.84 | 0.73 | 0.78 | 1,863 |
| neutral | 0.62 | 0.62 | 0.62 | 1,606 |
| angry | 0.45 | 0.54 | 0.49 | 572 |
| surprise | 0.50 | 0.60 | 0.54 | 488 |
| sad | 0.51 | 0.57 | 0.54 | 283 |
| fear | 0.59 | 0.73 | 0.65 | 80 |
| disgust | 0.49 | 0.53 | 0.51 | 76 |

Reading the numbers: happy and neutral are reliable; anger, sadness and disgust are often confused with each other,
which is expected for short Reddit comments. A single emotion word ("scared", "happy") is answered directly
without the model. Training takes about 35 seconds on a laptop CPU and the saved model is 5 MB.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                    # add requirements-face.txt for photo/webcam mood
cp .env.example .env                               # add your Spotify app's client id and secret
python run.py                                      # http://localhost:5000
```

Or with Docker: `docker compose up --build` (add `--build-arg WITH_FACE=1` in the compose file for the face model).

Spotify credentials come from a free app at <https://developer.spotify.com/dashboard>; MoodSync uses the
client-credentials flow, so no user login is needed. Without them, mood reading still works and the page explains
that music lookups are off.

To retrain the text model: `python scripts/train_text_model.py` (downloads GoEmotions into `data/`, rewrites the
model and the metrics file).

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| POST | `/analyze_text` | `{"text": "..."}` (max 2,000 characters) | mood, confidence, score per mood, tracks |
| POST | `/analyze_image` | form field `image` (JPG/PNG/BMP/WEBP/TIFF, max 10 MB) | same, or 422 with the reason |
| POST | `/analyze_webcam` | `{"image": "data:image/jpeg;base64,..."}` | same |
| POST | `/search_music` | `{"query": "..."}` | tracks |
| GET | `/health` | | which parts are running |

## Project layout

```
app/main.py                 Flask app factory and routes
app/emotion/text_analyzer.py    loads text_model.joblib, single-word shortcut, keyword fallback
app/emotion/facial_analyzer.py  DeepFace with face-crop refinement (optional)
app/spotify/client.py       mood -> searches, de-duplication, per-artist cap, 10-minute cache
scripts/train_text_model.py training and evaluation on GoEmotions
tests/                      33 tests, no network: fake Spotify and fake face model
```

## Tests

`pytest -q` runs 33 tests offline: the trained model on clear sentences, every route's success and error paths
(no face, bad upload, oversize file, missing parts), and the Spotify mood search (artist cap, de-duplication,
one failing query, caching). CI runs them on Python 3.12 and 3.13, then builds the Docker image and checks a real
prediction through `/analyze_text`.

## Limits

- The text model is a linear model on word and character patterns; it does not understand sarcasm or long context.
  A fine-tuned transformer would score higher but needs a GPU-sized install.
- It learns word associations from Reddit, so it can be fooled: "I passed my exam!" reads as sad (68%), because
  "passed" there usually means "passed away". Adding "best day ever" flips it to happy.
- GoEmotions is Reddit English; other styles of writing and other languages will be read less accurately.
- Spotify's search does not expose mood features any more, so the mood-to-music mapping is genre and keyword based.

## License

MIT. GoEmotions data is Apache-2.0 (Google Research).
