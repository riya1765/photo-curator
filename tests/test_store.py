import json
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient
from .test_guest import RED, FakeEngine, jpg, scan, web  # noqa: F401  (web is a fixture)

from guest import create_guest_app
from store import FileStore, PostgresStore

URL = os.getenv("TEST_DATABASE_URL")
needs_db = pytest.mark.skipif(not URL, reason="set TEST_DATABASE_URL to test PostgreSQL")


@pytest.fixture
def db(web, tmp_path):  # noqa: F811
    out = tmp_path / "output"
    (out / "groups.json").write_text(json.dumps({}))
    store = PostgresStore(URL)
    for table in ("events", "saved_people", "photos"):
        store.run(f"DELETE FROM {table}")
    assert store.load(FileStore(out)) == (4, 4, 0)
    yield store
    store.pool.close()


@needs_db
def test_database_gives_the_same_data_as_files(db, tmp_path):
    files = FileStore(tmp_path / "output")
    assert db.rows()[1] == files.rows()[1]
    for a, b in zip(db.faces(), files.faces()):
        assert a == b if isinstance(a, list) else np.allclose(a, b)


@needs_db
def test_people_and_events(db):
    db.save_person("Asha", [1.0, 0.0])
    db.save_person("Asha", [0.0, 1.0])
    assert db.people() == {"Asha": [0.0, 1.0]}
    db.forget_person("Asha")
    db.add_event({"visit": "x", "did": "search", "sure": 3})
    assert db.people() == {} and db.events()[-1]["sure"] == 3


@needs_db
def test_the_app_runs_on_the_database(db, tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", URL)
    app = create_guest_app(FakeEngine(), tmp_path / "nothing here", [tmp_path / "photos"])
    d = scan(TestClient(app), who=RED).json()
    assert len(d["mine"]) == 1 and db.events()[-1]["did"] == "search"


def test_codes_for_guests_and_team(web, tmp_path):  # noqa: F811
    app = create_guest_app(FakeEngine(), tmp_path / "output", [tmp_path / "photos"],
                           code="guest-code", team_code="team-code")
    guest, team, nobody = (TestClient(app, base_url="http://example.com") for _ in range(3))
    assert guest.get("/?code=guest-code").status_code == 200
    assert team.get("/?code=team-code").status_code == 200
    assert nobody.get("/?code=wrong").status_code == 403
    assert [c.get("/team").status_code for c in (guest, team, nobody)] == [403, 200, 403]
    assert [c.get("/api/team").json()["team"] for c in (guest, team)] == [False, True]
    assert guest.post("/api/team/upload", files={"picture": ("x", jpg(RED))}).status_code == 403


def test_someone_not_in_the_photos_sees_nothing_on_a_shared_link(web, tmp_path):  # noqa: F811
    faces = tmp_path / "output/faces.npz"
    with np.load(faces) as z:                       # an album with only the blue person
        blue = np.char.find(z["owner"], "red") < 0
        kept = {k: z[k][blue] for k in ("vecs", "owner", "box", "group")}
    np.savez(faces, **kept)
    app = create_guest_app(FakeEngine(), tmp_path / "output", [tmp_path / "photos"], code="c")
    client = TestClient(app)
    client.get("/?code=c")
    d = scan(client, who=RED).json()
    assert d["mine"] == d["maybe"] == d["venue"] == []
