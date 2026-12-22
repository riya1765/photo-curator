"""Run with: python -m pytest   (no CLIP download needed)"""
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageFilter

from check import score as check_score
from curator.blur import sharpness
from curator.clip_model import (GOOD_PROMPTS, JUNK_PROMPTS, NO_PEOPLE_PROMPTS,
                                PEOPLE_PROMPTS, VENUE_PROMPTS, zero_shot)
from curator.config import Config
from curator.ingest import detect_source, find_photos, load_image, read_exif
from curator.pipeline import run
from curator.select import dedupe, mmr
from app import create_app
from evaluate import make_label_page, score as eval_score


def unit(*rows):
    v = np.array(rows, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def pattern(seed, size=(640, 480)):
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (12, 16, 3), dtype=np.uint8)
    return Image.fromarray(small).resize(size, Image.Resampling.NEAREST)


class FakeClip:
    """Stands in for CLIP: the vector is just a tiny copy of the photo."""
    def embed_images(self, images):
        v = np.stack([np.asarray(i.resize((16, 12))).ravel() / 255 - .5 for i in images])
        return unit(*v)

    def embed_texts(self, texts):
        return unit(*np.random.default_rng(0).normal(size=(len(texts), 16 * 12 * 3)))


@pytest.mark.parametrize("name,make,model,want", [
    ("IMG-20261201-WA0007.jpg", "", "", "whatsapp"),
    ("WhatsApp Image 2026-12-01.jpeg", "", "", "whatsapp"),
    ("Screenshot_2026.png", "", "", "screenshot"),
    ("IMG_1.HEIC", "Apple", "iPhone 15", "iphone"),
    ("a.jpg", "samsung", "SM-S911B", "android"),
    ("a.jpg", "Sony", "XQ-CT54", "android"),
    ("a.jpg", "SONY", "ILCE-7M4", "dslr"),
    ("a.jpg", "NIKON CORPORATION", "D5600", "dslr"),
    ("a.jpg", "", "", "unknown"),
])
def test_source(name, make, model, want):
    assert detect_source(name, {"make": make, "model": model}) == want


def test_blur_lowers_sharpness():
    img, limit = pattern(1), Config().blur_threshold
    assert sharpness(img) > limit
    # Far below the limit the exact order is only rounding noise, so it is not tested
    for radius in (3, 5, 10):
        assert sharpness(img.filter(ImageFilter.GaussianBlur(radius))) < limit


def test_dark_photo_is_not_called_blurry():
    img = pattern(1)
    dark = img.point(lambda p: p * 0.35)
    soft = img.filter(ImageFilter.GaussianBlur(4))
    limit = Config().blur_threshold
    assert sharpness(img) > limit and sharpness(dark) > limit
    assert sharpness(soft) < limit


def test_speaker_slide_and_venue():
    groups = [list(JUNK_PROMPTS.values()), list(GOOD_PROMPTS.values()),
              PEOPLE_PROMPTS, NO_PEOPLE_PROMPTS, list(VENUE_PROMPTS.values())]

    class Stub:
        def embed_texts(self, texts):
            return np.eye(6)[[next((i for i, g in enumerate(groups) if t in g), 5)
                              for t in texts]]

    speaker_with_slide = [.5, .3, .4, 0, 0, 0]
    bare_slide = [.5, .3, 0, .4, 0, 0]
    empty_hall = [.2, .3, 0, .4, .5, 0]
    no_people, is_venue, _, _ = zero_shot(
        np.array([speaker_with_slide, bare_slide, empty_hall]), Stub())
    assert [bool(x > .5) for x in no_people] == [False, True, True]
    assert not is_venue[1] and is_venue[2]


def test_dedupe_keeps_best_copy():
    vecs = unit([1, 0], [1, .01], [0, 1])
    scores = np.array([.5, .9, .7])
    assert dedupe(vecs, scores, np.array([9, 9, 9]), .96) == {1: 1, 2: 2, 0: 1}
    # a larger original beats a better scoring WhatsApp copy
    assert dedupe(vecs, scores, np.array([12, 2, 9]), .96) == {0: 0, 2: 2, 1: 0}


def test_follows_shortcuts(tmp_path):
    real, photos = tmp_path / "real", tmp_path / "photos"
    real.mkdir(), photos.mkdir()
    pattern(1).save(real / "a.jpg")
    (photos / "link").symlink_to(real, target_is_directory=True)
    (real / "loop").symlink_to(photos, target_is_directory=True)
    assert [p.name for p in find_photos(photos)] == ["a.jpg"]


def test_mmr_prefers_variety():
    vecs = unit([1, 0], [1, .3], [0, 1])
    scores = np.array([.9, .88, .7])
    assert mmr(vecs, scores, 2, lam=1.0) == [0, 1]   # quality only
    assert mmr(vecs, scores, 2, lam=0.5) == [0, 2]   # variety wins


def test_heic_with_exif(tmp_path):
    exif = Image.Exif()
    exif[271], exif[272] = "Apple", "iPhone 15"
    p = tmp_path / "x.heic"
    pattern(2).save(p, exif=exif.tobytes())
    assert load_image(p)[0].size == (640, 480)
    assert detect_source(p, read_exif(p)) == "iphone"


def test_full_run(tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    for i in range(10):
        pattern(i).save(photos / f"p{i}.jpg", quality=95)
    pattern(0).save(photos / "p0_copy.jpg", quality=80)
    pattern(3).filter(ImageFilter.GaussianBlur(25)).save(photos / "soft.jpg")
    (photos / "broken.jpg").write_bytes(b"not a photo")

    cfg = Config(junk_threshold=1.1)  # the fake model cannot judge junk
    first = run(photos, tmp_path / "out", cfg, FakeClip())
    assert first["photos_analysed"] == 12
    assert len(first["could_not_open"]) == 1
    assert first["duplicates_removed"] == 1
    assert first["auto_flagged_junk"] == 1
    assert len(first["picks"]) == 6
    second = run(photos, tmp_path / "out", cfg, FakeClip())
    assert (first.pop("speed")["new_photos"], second.pop("speed")["new_photos"]) == (12, 0)
    assert second == first  # same answer from the cache


def test_label_page(tmp_path):
    photos, out = tmp_path / "photos", tmp_path / "out"
    photos.mkdir()
    for i in range(3):
        pattern(i).save(photos / f"p{i}.jpg")
    run(photos, out, Config(junk_threshold=1.1), FakeClip())
    page = make_label_page(out, 150)
    assert page.read_text(encoding="utf-8").count("data:image/jpeg") == 3


def test_web_app(tmp_path):
    app = create_app(FakeClip(), Config(junk_threshold=1.1), tmp_path)
    web = TestClient(app)
    files = []
    for i in range(8):
        buf = io.BytesIO()
        pattern(i).save(buf, "JPEG")
        files.append(("photos", ("../same.jpg", buf.getvalue(), "image/jpeg")))
    r = web.post("/curate", files=files)
    assert r.status_code == 200 and "Top picks (6)" in r.text
    assert web.post("/curate", files=[("photos", ("a.txt", b"hi"))]).status_code == 400
    assert web.get("/").status_code == 200


def test_evaluate():
    labels = [{"file": f, "is_junk": j} for f, j in zip("abcd", "1100")]
    results = [{"file": f, "status": s} for f, s in
               zip("abcd", ["junk", "good", "blurry", "good"])]
    got = eval_score(labels, results)
    assert got["precision"] == got["recall"] == 0.5


def test_check_score():
    key = [{"kind": "junk", "said": 1}, {"kind": "junk", "said": 0},
           {"kind": "pair", "said": 1}, {"kind": "pair", "said": 0}]
    answers = [{"id": str(i), "answer": a} for i, a in enumerate("1010")]
    got = check_score(answers, key)
    assert got["unusable"] == {"pipeline_said_yes": "1 of 1 correct",
                               "pipeline_said_no": "1 of 1 correct"}
    assert got["same_shot"]["pipeline_said_yes"] == "1 of 1 correct"
