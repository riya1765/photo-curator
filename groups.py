"""Measure all group photos once, then print the best ones.

    python groups.py photos [more folders] [--count 5] [--people 3] [--camera dslr iphone]

Needs `main.py` and `guest.py index` first. Stop and start it any time: it carries on.
The same list, with pictures, is on the team page of `guest.py serve`.
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from curator.config import Config
from curator.faces import BIG_SIDE
from curator.groups import (MESH, MOST_PEOPLE, FaceCheck, best, light, main_faces, measure,
                            order, posed)
from curator.ingest import load_image
from curator.labels import place_of


def fill(row, here, box, group, out, result):
    """The parts that need only saved data: face positions, person numbers, small copy."""
    main = main_faces(box[here])
    row["order"], row["light"] = order(box[here][main]), None
    row["who"] = group[here][main].tolist()
    thumb = Path(out) / "thumbs" / f"{result['key']}.jpg"
    if thumb.exists():
        with Image.open(thumb) as small:
            longer = (float(result["pixels"]) * max(small.size) / min(small.size)) ** 0.5
            row["light"] = light(small, box[here][main], min(longer, BIG_SIDE))


def index(out, roots, weights=None, seconds=None):
    out, cfg, saved = Path(out), Config(), Path(out) / "groups.json"
    done = json.loads(saved.read_text(encoding="utf-8")) if saved.exists() else {}
    places = out / "places.json"
    places = json.loads(places.read_text(encoding="utf-8")) if places.exists() else {}
    with open(out / "results.csv", encoding="utf-8") as f:
        rows = {r["file"]: r for r in csv.DictReader(f)}
    with np.load(out / "faces.npz") as z:
        owner, box, group = z["owner"], z["box"], z["group"]
    todo = []
    done = {f: r for f, r in done.items() if f in rows}
    for r in done.values():         # quick, so always up to date with the rules
        fill(r, owner == r["file"], box, group, out, rows[r["file"]])
    for file in np.unique(owner).tolist():
        r = rows.get(file)
        if file in done or r is None or r["status"] not in ("good", "picked", "venue"):
            continue
        boxes = box[owner == file]
        if 3 <= len(main_faces(boxes)) <= MOST_PEOPLE:
            todo.append((file, boxes))
    print(f"{len(done)} photos measured before, {len(todo)} to do")
    if not todo:
        saved.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
        return done
    if not (Path("models") / MESH).exists():
        raise SystemExit(f"Missing models/{MESH}. See 'Running it' in README.md")
    from curator.clip_model import ClipModel  # PyTorch is needed only for measuring
    clip = ClipModel(cfg.model_name, weights or cfg.pretrained)
    check = FaceCheck(Path("models") / MESH, clip)
    vecs = np.stack([np.load(out / "cache" / f"{rows[f]['key']}.npz")["vec"] for f, _ in todo])
    pose, start = posed(vecs, clip), time.time()

    def save():
        saved.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")

    for n, (file, boxes) in enumerate(todo):
        path = next((Path(r) / file for r in roots if (Path(r) / file).exists()), None)
        if path is None:
            continue
        r = rows[file]
        done[file] = {"file": file, "city": place_of(file, places)[0], "source": r["source"],
                      "posed": round(float(pose[n]), 3), "aesthetic": float(r["aesthetic"]),
                      "sharp": round(min(float(r["sharpness"]) / (2 * cfg.blur_threshold), 1), 3),
                      **measure(np.asarray(load_image(path, BIG_SIDE)[0]), boxes, check)}
        fill(done[file], owner == file, box, group, out, r)
        if n % 25 == 24:
            print(f"  {n + 1}/{len(todo)}")
            save()
        if seconds and time.time() - start > seconds:
            break
    save()
    return done


def photo_vectors(out, files):
    with open(Path(out) / "results.csv", encoding="utf-8") as f:
        key = {r["file"]: r["key"] for r in csv.DictReader(f)}
    return {f: np.load(Path(out) / "cache" / f"{key[f]}.npz")["vec"] for f in files}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--out", default=os.getenv("PHOTO_OUT", "output"))
    ap.add_argument("--weights")
    ap.add_argument("--seconds", type=float, help="stop after this long and save")
    ap.add_argument("--count", type=int, default=5)
    ap.add_argument("--people", type=int, default=4, help="at least this many people")
    ap.add_argument("--camera", nargs="*", default=[], choices=["dslr", "iphone", "android"])
    ap.add_argument("--city", default="")
    ap.add_argument("--weak", action="store_true", help="also photos with one small problem")
    a = ap.parse_args()
    rows = list(index(a.out, a.folders, a.weights, a.seconds).values())
    for r in best(rows, photo_vectors(a.out, [r["file"] for r in rows]), a.count, a.people,
                  a.camera, a.city, weak=a.weak):
        print(r["file"], f"{r['people']} people, {r['source']}:",
              ", ".join(r["problems"] + r["notes"]) or "no problems found")
