import random

from app.spotify.client import MOOD_QUERIES, SpotifyClient


def item(i, artist):
    return {"id": f"id{i}", "name": f"Track {i}", "artists": [{"name": artist}], "preview_url": None,
            "album": {"name": "Album", "images": [{"url": "https://img/1"}]},
            "external_urls": {"spotify": f"https://open.spotify.com/track/id{i}"}}


class FakeSp:
    def __init__(self, fail_on=()):
        self.queries = []
        self.fail_on = set(fail_on)

    def search(self, q, type, limit):
        self.queries.append(q)
        if q in self.fail_on:
            raise RuntimeError("boom")
        # every query returns the same artist five times plus a few others
        items = [item(f"{q}{i}", "Same Artist") for i in range(5)] + [item(f"{q}x{i}", f"Artist {i}") for i in range(5)]
        return {"tracks": {"items": items}}


def test_not_configured_returns_nothing(monkeypatch):
    monkeypatch.delenv("SPOTIFY_CLIENT_ID", raising=False)
    monkeypatch.delenv("SPOTIFY_CLIENT_SECRET", raising=False)
    c = SpotifyClient()
    assert not c.configured
    assert c.get_recommendations_by_emotion("happy") == [] and c.search_tracks("x") == []


def test_mood_uses_every_query_limits_artists_and_dedupes():
    sp = FakeSp()
    tracks = SpotifyClient(sp=sp, rng=random.Random(0)).get_recommendations_by_emotion("sad", limit=12)
    assert sp.queries == MOOD_QUERIES["sad"]
    assert len(tracks) == 12
    assert sum(t["artists"] == ["Same Artist"] for t in tracks) <= 2
    assert len({t["id"] for t in tracks}) == len(tracks)
    assert tracks[0]["album_image"] == "https://img/1"


def test_one_failing_query_does_not_sink_the_rest():
    sp = FakeSp(fail_on={MOOD_QUERIES["happy"][0]})
    assert SpotifyClient(sp=sp).get_recommendations_by_emotion("happy")


def test_unknown_mood_falls_back_to_neutral_queries():
    sp = FakeSp()
    SpotifyClient(sp=sp).get_recommendations_by_emotion("bored")
    assert sp.queries == MOOD_QUERIES["neutral"]


def test_results_are_cached():
    sp = FakeSp()
    c = SpotifyClient(sp=sp)
    c.search_tracks("lofi")
    c.search_tracks("lofi")
    assert sp.queries == ["lofi"]


def test_search_failure_returns_empty_list():
    assert SpotifyClient(sp=FakeSp(fail_on={"bad"})).search_tracks("bad") == []
