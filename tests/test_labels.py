import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from curator.config import Config
from curator.labels import place_of, rank_scores, safe_name
from curator.pipeline import run
from studio import create_studio
from tests.test_pipeline import FakeClip, pattern


def test_place_of():
    places = {"A_LAUNCH": ["Mumbai", "Launch"]}
    assert place_of("A_LAUNCH/x.jpg", places) == ("Mumbai", "Launch")
    assert place_of("Bangalore/Startup Clinic/x.jpg", {}) == ("Bangalore", "Startup Clinic")
    assert place_of("Jaipur/x.jpg", {}) == ("Jaipur", "Unsorted")


def test_names_cannot_leave_the_folder():
    assert "/" not in safe_name("../../secret") and "\\" not in safe_name("a\\b")
    for bad in ("..", "  ", "CON"):
        with pytest.raises(ValueError):
            safe_name(bad)


def test_examples_change_the_ranking():
    vecs = np.eye(4)[[0, 0, 1, 1, 2]] + 0.01
    assert set(np.argsort(-rank_scores(vecs, [0], [2]))[:2]) == {0, 1}
    assert set(np.argsort(-rank_scores(vecs, [2], [0]))[:2]) == {2, 3}


def test_studio(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    photos = tmp_path / "photos"
    (photos / "Delhi" / "Launch").mkdir(parents=True)
    for i in range(6):
        pattern(i).save(photos / "Delhi" / "Launch" / f"p{i}.jpg")
    run(photos, "output", Config(junk_threshold=1.1), FakeClip())
    web = TestClient(create_studio("output", [photos], lambda t: FakeClip().embed_texts([t])[0]))

    assert web.get("/").status_code == 200
    assert web.post("/api/label", json={"name": "..", "text": ""}).status_code == 400
    assert web.post("/api/label", json={"name": "Candid", "text": "smiling"}).status_code == 200
    file = "Delhi/Launch/p0.jpg"
    assert web.post("/api/mark", json={"label": "Candid", "file": file, "answer": "yes"}).is_success
    bad = {"label": "Candid", "file": "../x.jpg", "answer": "yes"}
    assert web.post("/api/mark", json=bad).status_code == 400
    left = web.get("/api/photos", params={"label": "Candid", "city": "Delhi"}).json()
    assert left["total"] == 5
    assert web.post("/api/export", json={}).json()["copied"] == 1
    assert (tmp_path / "albums/Delhi/Launch/Candid/p0.jpg").exists()
    assert (photos / "Delhi/Launch/p0.jpg").exists()
    assert json.loads((tmp_path / "output/labels.json").read_text())["Candid"]["yes"] == [file]
