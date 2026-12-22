import cv2
import numpy as np
from PIL import Image

from curator.faces import build_index
from curator.groups import best, main_faces, order, tilt


def boxes(points, size=60):
    return np.array([[x, y, 50, size] for x, y in points], float)


def test_rows_beat_a_scattered_crowd():
    row = order(boxes([(i * 100, 200) for i in range(6)]))
    two = order(boxes([(i * 100, 200) for i in range(5)] + [(50 + i * 100, 300) for i in range(4)]))
    crowd = order(boxes(np.random.default_rng(0).random((8, 2)) * [900, 400]))
    assert row > 0.95 and two > 0.85 and crowd < 0.5


def test_small_faces_behind_are_ignored():
    b = np.array([[0, 0, 80, 100], [200, 0, 80, 100], [400, 0, 20, 30]], float)
    assert main_faces(b).tolist() == [0, 1]


def test_tilt_of_a_turned_camera():
    img = np.full((800, 1000, 3), 255, np.uint8)
    for x in range(150, 900, 150):
        cv2.line(img, (x, 50), (x, 750), (0, 0, 0), 4)
    turned = cv2.warpAffine(img, cv2.getRotationMatrix2D((500, 400), 5, 1), (1000, 800),
                            borderValue=(255, 255, 255))
    assert abs(tilt(img)) < 0.6 and 4 < abs(tilt(turned)) < 6
    assert tilt(np.zeros((300, 300, 3), np.uint8)) is None


def photo(file, who, **change):
    return {"file": file, "city": "Delhi", "source": "dslr", "people": 5, "facing": 5,
            "closed": 0, "off_centre": 0.0, "edge": 0.1, "tilt": 0.0, "order": 0.9,
            "posed": 0.9, "aesthetic": 0.8, "sharp": 0.9, "who": who, "light": 180, **change}


def test_best_prefers_good_photos_and_other_people():
    rows = [photo("tilted", [1], tilt=6.0), photo("messy", [2], order=0.2), photo("good", [3]),
            photo("same people", [3], order=0.8), photo("few", [4], people=3),
            photo("phone", [5], source="android")]
    vecs = {r["file"]: np.eye(6)[i] for i, r in enumerate(rows)}
    names = [r["file"] for r in best(rows, vecs, 3)]
    assert names == ["good", "phone", "same people"]        # bad ones never fill the list
    assert best(rows, vecs, 9)[-1]["again"] and len(best(rows, vecs, 9)) == 3
    weak = [r["file"] for r in best(rows, vecs, 9, weak=True)]
    assert set(weak) == {"good", "phone", "same people", "tilted", "messy"}
    only = best(rows, vecs, 1, skip={"good"}, cameras=["dslr"])
    assert only[0]["file"] == "same people"


def test_only_new_photos_are_scanned(tmp_path):
    seen = []

    class Engine:
        def all_faces(self, img):
            seen.append(1)
            return []

    for n in "ab":
        Image.new("RGB", (20, 20)).save(tmp_path / f"{n}.jpg")
    build_index(Engine(), ["a.jpg"], [tmp_path], tmp_path / "f.npz")
    build_index(Engine(), ["a.jpg", "b.jpg"], [tmp_path], tmp_path / "f.npz")
    assert len(seen) == 2


def test_screens_talks_and_dark_photos_are_not_offered():
    rows = [photo("screen", [1], posed=0.07), photo("lamp", [2], facing=3),
            photo("dark", [3], light=70)]
    vecs = {r["file"]: np.eye(3)[i] for i, r in enumerate(rows)}
    assert best(rows, vecs) == []
    assert [r["file"] for r in best(rows, vecs, weak=True)] == ["dark"]
