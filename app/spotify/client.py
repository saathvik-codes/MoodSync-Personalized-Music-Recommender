"""Spotify access for mood-based music.

Spotify closed its ``/recommendations`` and audio-features endpoints to new apps in November 2024, so moods are
turned into searches instead: each mood has a few genre filters and mood words, the results are pooled, at most
two tracks are kept per artist, and the list is shuffled so repeat visits are not identical.

Without credentials (``SPOTIFY_CLIENT_ID`` / ``SPOTIFY_CLIENT_SECRET``) the client reports ``configured=False``
and returns no tracks; the app says so instead of showing placeholder songs.
"""
from __future__ import annotations

import logging
import os
import random
import time
from typing import Any

logger = logging.getLogger(__name__)

MOOD_QUERIES: dict[str, list[str]] = {
    "happy": ['genre:"pop" feel good', 'genre:"dance" happy', 'genre:"funk" upbeat'],
    "sad": ['genre:"acoustic" sad', 'genre:"piano" melancholy', 'genre:"singer-songwriter" heartbreak'],
    "angry": ['genre:"rock" rage', 'genre:"metal" aggressive', 'genre:"punk" angry'],
    "fear": ['genre:"ambient" calm', 'genre:"classical" soothing', 'genre:"chill" relax'],
    "surprise": ['genre:"indie" eclectic', 'genre:"alternative" unexpected', 'genre:"electronic" experimental'],
    "disgust": ['genre:"grunge"', 'genre:"alternative" raw', 'genre:"punk"'],
    "neutral": ['genre:"lo-fi" focus', 'genre:"chill" study', 'genre:"indie" mellow'],
}
CACHE_SECONDS = 600


def _track(item: dict[str, Any]) -> dict[str, Any]:
    images = item.get("album", {}).get("images") or []
    return {
        "id": item.get("id"),
        "name": item.get("name"),
        "artists": [a.get("name") for a in item.get("artists", [])],
        "album": item.get("album", {}).get("name"),
        "preview_url": item.get("preview_url"),
        "external_url": item.get("external_urls", {}).get("spotify"),
        "album_image": images[0]["url"] if images else None,
    }


class SpotifyClient:
    def __init__(self, sp: Any | None = None, rng: random.Random | None = None):
        self.rng = rng or random.Random()
        self._cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}
        self.sp = sp
        if self.sp is None:
            client_id, secret = os.getenv("SPOTIFY_CLIENT_ID"), os.getenv("SPOTIFY_CLIENT_SECRET")
            if client_id and secret:
                import spotipy
                from spotipy.oauth2 import SpotifyClientCredentials

                self.sp = spotipy.Spotify(
                    client_credentials_manager=SpotifyClientCredentials(client_id=client_id, client_secret=secret),
                    requests_timeout=8, retries=2)
            else:
                logger.warning("Spotify credentials not set; music lookups are off")

    @property
    def configured(self) -> bool:
        return self.sp is not None

    def _search(self, query: str, limit: int) -> list[dict[str, Any]]:
        cached = self._cache.get(query)
        if cached and time.monotonic() - cached[0] < CACHE_SECONDS:
            return cached[1]
        items = self.sp.search(q=query, type="track", limit=limit)["tracks"]["items"]
        tracks = [_track(i) for i in items if i]
        self._cache[query] = (time.monotonic(), tracks)
        return tracks

    def get_recommendations_by_emotion(self, emotion: str, limit: int = 12) -> list[dict[str, Any]]:
        if not self.configured:
            return []
        pool: list[dict[str, Any]] = []
        for query in MOOD_QUERIES.get(emotion, MOOD_QUERIES["neutral"]):
            try:
                pool.extend(self._search(query, limit=20))
            except Exception as exc:  # one failed query should not sink the rest
                logger.warning("Spotify search failed for %r: %s", query, exc)
        self.rng.shuffle(pool)
        picked, seen_ids, per_artist = [], set(), {}
        for t in pool:
            lead = (t["artists"] or ["?"])[0]
            if t["id"] in seen_ids or per_artist.get(lead, 0) >= 2:
                continue
            seen_ids.add(t["id"])
            per_artist[lead] = per_artist.get(lead, 0) + 1
            picked.append(t)
            if len(picked) == limit:
                break
        return picked

    def search_tracks(self, query: str, limit: int = 12) -> list[dict[str, Any]]:
        if not self.configured:
            return []
        try:
            return self._search(query.strip()[:200], limit=limit)
        except Exception as exc:
            logger.warning("Spotify search failed: %s", exc)
            return []
