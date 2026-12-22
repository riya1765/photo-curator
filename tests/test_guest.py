"""The real face models are replaced by a fake that reads the picture's colour."""
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from curator.faces import (FaceEngine, build_index, group_faces,
                           head_turn, might_be, needs_second_look, overlap,
                           remove_doubtful)
from curator.hide import blur_faces
from guest import add_groups, create_guest_app
from share import find_link

RED, BLUE = (220, 0, 0), (0, 0, 220)


class FakeEngine:
    """One face per picture: colour = who, green level = how far the head is turned."""
    def faces(self, img):
        r, g, b = np.asarray(img).reshape(-1, 3).mean(axis=0)
        v = np.array([r, 0, b]) / np.hypot(r, b)
        return [{"box": [0, 0, 50, 50], "vec": v, "turn": (g - 100) / 200 if g > 20 else 0.0}]

    all_faces = faces


def jpg(colour, green=0):
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (colour[0], green, colour[2])).save(buf, "JPEG", quality=95)
    return buf.getvalue()


@pytest.fixture
def web(tmp_path):
    photos, out = tmp_path / "photos", tmp_path / "output"
    (photos / "Jaipur").mkdir(parents=True), (photos / "Delhi").mkdir(), out.mkdir()
    lines = ["file,status,key"]
    for name, colour, status in (("Jaipur/red.jpg", RED, "good"), ("Jaipur/blue.jpg", BLUE, "good"),
                                 ("Jaipur/hall.jpg", BLUE, "venue"), ("Delhi/hall.jpg", BLUE, "venue")):
        (photos / name).write_bytes(jpg(colour))
        lines.append(f"{name},{status},k")
    (out / "results.csv").write_text("\n".join(lines))
    files = [x.split(",")[0] for x in lines[1:]]
    assert build_index(FakeEngine(), files, [photos], out / "faces.npz") == (4, 0)
    add_groups(out)
    clock = [1000.0]
    client = TestClient(create_guest_app(FakeEngine(), out, [photos], now=lambda: clock[0]))
    client.clock = clock
    return client


def scan(web, who=RED, second=None, token=None, consent="yes", flat=False, count=4):
    s = web.get("/api/start").json()
    turn = 0 if flat else s["direction"]
    pics = [jpg(who), jpg(second or who, 100 + 60 * turn), jpg(who, 100 - 60 * turn), jpg(who)]
    data = {"token": token or s["token"], "consent": consent, "city": "Jaipur"}
    return web.post("/api/find", data=data,
                    files=[("frames", (f"{i}.jpg", p)) for i, p in enumerate(pics[:count])])


def test_sure_maybe_and_venue(web):
    d = scan(web).json()
    v = d["visit"]
    assert (len(d["mine"]), len(d["venue"])) == (1, 1)  # red.jpg and the Jaipur hall
    pic = Image.open(io.BytesIO(web.get(f"/photo/{v}/{d['mine'][0]}").content))
    assert pic.getpixel((5, 5))[0] > 150
    assert len(d["maybe"]) == 1                         # blue.jpg was taken next to red.jpg
    assert web.get(f"/photo/{v}/3").status_code == 404  # the Delhi hall was never offered
    assert web.get("/photo/guess/0").status_code == 404
    web.clock[0] += 31 * 60
    assert web.get(f"/photo/{v}/0").status_code == 404


def test_answers_move_photos(web):
    d = scan(web).json()
    v, sure, maybe = d["visit"], d["mine"][0], d["maybe"][0]
    d = web.post(f"/api/answer/{v}/{maybe}/yes").json()
    assert set(d["mine"]) == {sure, maybe} and maybe not in d["maybe"]
    d = web.post(f"/api/answer/{v}/{maybe}/no").json()
    assert d["mine"] == [sure] and maybe not in d["maybe"]
    assert web.post(f"/api/answer/{v}/99/yes").status_code == 404
    assert web.post(f"/api/answer/wrong/{maybe}/yes").status_code == 404


def test_checks_before_searching(web):
    assert scan(web, consent="").status_code == 400
    assert "all four" in scan(web, count=3).json()["detail"]
    assert "same person" in scan(web, second=BLUE).json()["detail"]
    assert "turn your head" in scan(web, flat=True).json()["detail"]
    assert "try again" in scan(web, token="made-up").json()["detail"]


def test_too_many_tries(web):
    codes = [scan(web).status_code for _ in range(9)]
    assert codes[:8] == [200] * 8 and codes[8] == 429


def at(similarity):
    """A unit vector with this similarity to [1, 0]."""
    return [similarity, float(np.sqrt(1 - similarity ** 2))]


def test_head_turn():
    face = [0, 0, 0, 0, 10, 10, 30, 10]
    assert head_turn(np.array(face + [20, 20])) == pytest.approx(0)
    assert head_turn(np.array(face + [27, 20])) > 0.2 > -0.2 > head_turn(np.array(face + [13, 20]))


def people(seed=0):
    """12 photos with the same two people in each, as noisy 128-number faces."""
    rng = np.random.default_rng(seed)
    unit = lambda v: v / np.linalg.norm(v)
    a, b = unit(rng.normal(size=128)), unit(rng.normal(size=128))
    noisy = lambda v, n: unit(v + n * unit(rng.normal(size=128)))
    vecs = np.array([noisy(p, .8) for _ in range(12) for p in (a, b)], np.float32)
    owner = [f"p{i}" for i in range(12) for _ in (0, 1)]
    return vecs, owner, noisy(a, 1.5), unit(rng.normal(size=128))


def test_groups_are_people():
    vecs, owner, _, _ = people()
    group = group_faces(vecs, owner, ["X"] * 24, [90] * 24)
    assert len(set(group[0::2])) == len(set(group[1::2])) == 1 and group[0] != group[1]


def test_doubtful_small_face_leaves_the_group():
    vecs, owner, _, stranger = people()
    mixed = np.vstack([vecs[0::2], .55 * vecs[0] + .83 * stranger]).astype(np.float32)
    mixed /= np.linalg.norm(mixed, axis=1, keepdims=True)
    label = np.zeros(13, int)
    clean = remove_doubtful(mixed, label, np.array([200] * 12 + [80]))
    assert set(clean[:12]) == {0} and clean[12] != 0
    assert set(remove_doubtful(mixed, label, np.array([200] * 13))) == {0}


def test_maybe_uses_every_known_angle():
    front, side, other = np.eye(3)
    vecs = np.array([.8 * side + .6 * other, other])
    files, city = ["side view", "stranger"], ["X", "X"]
    assert might_be([front, front, front], vecs, files, city, "", set()) == []
    assert might_be([side, side, side], vecs, files, city, "", set()) == ["side view"]
    assert might_be([side, side, side], vecs, files, city, "", {"side view"}) == []


def test_second_look_adds_small_faces():
    def face(x, size, vec):
        return {"box": np.array([x, 0, size, size], float), "vec": vec, "turn": 0}

    class TwoLooks(FaceEngine):
        def __init__(self):
            pass

        def faces(self, img):
            if img.width == 1600:                      # boxes in small-photo pixels
                return [face(0, 300, "large"), face(400, 38, "blurry")]
            return [face(0, 600, "worse"), face(800, 76, "sharp"), face(2000, 50, "new")]

    got = TwoLooks().all_faces(Image.new("RGB", (3200, 1600)))
    assert [f["vec"] for f in got] == ["large", "sharp", "new"]
    assert list(got[0]["box"]) == [0, 0, 600, 600]
    assert overlap([0, 0, 10, 10], [20, 0, 10, 10]) == 0


def test_second_look_only_when_needed():
    def faces(count, size):
        return [{"box": [0, 0, size, size]}] * count

    assert not needs_second_look([], 2)
    assert not needs_second_look(faces(5, 200), 2)     # 5 people, 100 px in the first look
    assert needs_second_look(faces(10, 200), 2)        # crowd
    assert needs_second_look(faces(2, 70), 2)          # unclear: 35 px in the first look


def test_private_link(web, tmp_path):
    out, photos = tmp_path / "output", tmp_path / "photos"
    app = create_guest_app(FakeEngine(), out, [photos], code="s3cret", maybe_photos=0)
    friend, other = TestClient(app), TestClient(app)
    assert other.get("/").status_code == 403
    assert other.get("/api/start").status_code == 403
    assert other.get("/?code=wrong").status_code == 403
    assert friend.get("/?code=s3cret").status_code == 200
    d = scan(friend).json()
    assert len(d["mine"]) == 1 and d["maybe"] == []
    assert friend.get(f"/photo/{d['visit']}/0").status_code == 200
    assert other.get(f"/photo/{d['visit']}/0").status_code == 403


def test_share_link_is_read_from_the_log():
    log = ["INF Requesting new quick Tunnel on trycloudflare.com...",
           "INF |  https://blue-river-photo-test.trycloudflare.com   |"]
    assert find_link(log) == "https://blue-river-photo-test.trycloudflare.com"
    assert find_link(log[:1]) is None


@pytest.fixture
def team(web, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("team.GROUP_MIN", 1)
    app = create_guest_app(FakeEngine(), str(tmp_path / "output"), [tmp_path / "photos"], team=True)
    return TestClient(app)


def test_team_upload_save_and_folder(team, tmp_path):
    assert len(team.post("/api/team/upload", files={"picture": ("x.png", jpg(RED))}).json()["faces"]) == 1
    d = team.post("/api/team/search", json={"kind": "upload", "id": "last", "face": 0}).json()
    assert len(d["mine"]) == 1
    who = {"visit": d["visit"], "name": "Asha Rao"}
    assert team.post("/api/team/save", json=who).json() == {"name": "Asha Rao"}
    assert team.get("/api/team/names").json() == ["Asha Rao"]
    again = team.post("/api/team/search", json={"kind": "name", "id": "Asha Rao"}).json()
    assert len(again["mine"]) == 1
    assert team.post("/api/team/folder", json=who).json()["copied"] == 1
    assert (tmp_path / "albums/People/Asha Rao/Jaipur_red.jpg").exists()
    assert team.post("/api/team/folder", json={**who, "name": ".."}).status_code == 400
    team.post("/api/team/forget", json=who)
    assert team.get("/api/team/names").json() == []


def test_team_pick_a_face(team):
    person = team.get("/api/team/people").json()["people"][0]
    assert team.get(f"/api/team/face/{person['face']}").headers["content-type"] == "image/jpeg"
    d = team.post("/api/team/search", json={"kind": "group", "id": str(person["id"])}).json()
    assert len(d["mine"]) >= 1
    assert team.post("/api/team/upload", files={"picture": ("x", b"no")}).status_code == 400


def test_guests_never_get_the_team_page(web, team):
    assert web.get("/api/team").json() == {"team": False}
    assert web.get("/team").status_code == 404
    assert web.post("/api/team/upload", files={"picture": ("x", jpg(RED))}).status_code == 404
    assert team.get("/team").status_code == 200
    assert team.get("/team", headers={"host": "evil.example"}).status_code == 403


def test_picture_search_leaves_out_doubtful_faces():
    from curator.faces import find_by_picture
    def u(*v):
        return np.array(v, np.float32) / np.linalg.norm(v)
    vecs = np.stack([u(1, 0, 0), u(1, .1, 0), u(1, .2, 0), u(0, 1, 0), u(0, 1, .1), u(0, 1, .2)])
    owner, group = list("abcdef"), [0, 0, 0, 1, 1, 1]
    assert {f for f, _ in find_by_picture(u(1, .1, .1), vecs, owner, group)} == set("abc")
    assert find_by_picture(u(1, 1, 0), vecs[[0, 3]], ["a", "d"], [0, 1]) != []
    assert find_by_picture(u(.3, .3, 1), vecs, owner, group) == []


def test_city_filter_and_feedback(team, tmp_path):
    from feedback import report
    from store import open_store
    assert set(team.get("/api/team/cities").json()) <= {"Jaipur", "Delhi"}
    team.post("/api/team/upload", files={"picture": ("x.png", jpg(BLUE))})
    ask = {"kind": "upload", "id": "last"}
    everywhere = team.post("/api/team/search", json=ask).json()
    delhi = team.post("/api/team/search", json={**ask, "city": "Delhi"}).json()
    assert len(everywhere["mine"]) == 3 and len(delhi["mine"]) == 1
    assert delhi["maybe"] == [] and delhi["venue"] == []
    assert team.get("/api/team/people?city=Nowhere").json()["total"] == 0
    team.post(f"/api/answer/{everywhere['visit']}/{everywhere['mine'][0]}/no")
    total, _ = report(open_store(tmp_path / "output").events())
    assert (total["searches"], total["checked"], total["right"], total["wrong"]) == (2, 1, 2, 1)


def test_blur_hides_others_and_keeps_your_own_face():
    noise = np.random.default_rng(0).integers(0, 255, (400, 600, 3), np.uint8)
    out = np.asarray(blur_faces(Image.fromarray(noise), [(100, 100, 80, 80)], [(400, 100, 80, 80)]))
    assert out[120:160, 120:160].std() < noise[120:160, 120:160].std() / 2
    assert (out[100:180, 400:480] == noise[100:180, 400:480]).all()
