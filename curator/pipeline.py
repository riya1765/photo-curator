"""Connects the stages and writes the results."""
import csv
import hashlib
import html
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .blur import sharpness
from .clip_model import zero_shot
from .ingest import detect_source, find_photos, load_image, read_exif
from .select import dedupe, mmr


ANALYSIS_VERSION = 2  # raise this when blur.py or ingest.py changes, to redo the cache


def photo_key(path, cfg):
    s = path.stat()
    raw = "|".join(map(str, (path.resolve(), s.st_size, s.st_mtime_ns, cfg.model_name,
                             cfg.pretrained, ANALYSIS_VERSION)))
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def analyse(paths, model, cfg, out):
    """Open each photo once and save its vector, sharpness and EXIF.
    Results are cached, so a second run only touches new photos."""
    cache, thumbs = out / "cache", out / "thumbs"
    cache.mkdir(parents=True, exist_ok=True)
    thumbs.mkdir(exist_ok=True)
    rows, failed, batch, new = [], [], [], 0

    def flush():
        if not batch:
            return
        vecs = model.embed_images([img for _, img in batch])
        for (row, _), v in zip(batch, vecs):
            row["vec"] = v
            meta = {k: row[k] for k in ("source", "taken", "sharpness", "pixels")}
            np.savez(cache / f"{row['key']}.npz", vec=v, meta=json.dumps(meta))
        batch.clear()

    for n, path in enumerate(paths, 1):
        row = {"path": path, "key": photo_key(path, cfg)}
        saved = cache / f"{row['key']}.npz"
        if saved.exists():
            with np.load(saved) as z:
                row.update(json.loads(str(z["meta"])), vec=z["vec"])
            rows.append(row)
            continue
        try:
            img, pixels = load_image(path)
        except Exception as e:
            failed.append((path, f"{type(e).__name__}: {e}"))
            continue
        exif = read_exif(path)
        row.update(source=detect_source(path, exif), taken=exif["taken"],
                   sharpness=sharpness(img), pixels=pixels)
        small = img.copy()
        small.thumbnail((400, 400))
        small.save(thumbs / f"{row['key']}.jpg", quality=80)
        rows.append(row)
        new += 1
        batch.append((row, img))
        if len(batch) == cfg.batch_size:
            flush()
            print(f"  analysed {n}/{len(paths)}")
    flush()
    return rows, failed, new


def run(folder, out, cfg, model):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    # Skip our own output if it sits inside the photo folder
    paths = [p for p in find_photos(folder) if out.resolve() not in p.resolve().parents]
    if not paths:
        raise SystemExit(f"No photos found in {folder}")
    print(f"Found {len(paths)} photos")
    start = time.perf_counter()
    rows, failed, new = analyse(paths, model, cfg, out)
    seconds = time.perf_counter() - start
    if not rows:
        raise SystemExit("None of the photos could be opened")

    vecs = np.stack([r["vec"] for r in rows])
    no_people, is_venue, label, aesthetic = zero_shot(vecs, model)
    sharp = np.array([r["sharpness"] for r in rows])
    blurry = sharp < cfg.blur_threshold
    sharp01 = np.clip(sharp / (2 * cfg.blur_threshold), 0, 1)
    score = (cfg.w_content * (1 - no_people) + cfg.w_aesthetic * aesthetic
             + cfg.w_sharpness * sharp01)

    for i, r in enumerate(rows):
        r.update(no_people=float(no_people[i]), label=label[i],
                 aesthetic=float(aesthetic[i]), score=float(score[i]))
        about_people = no_people[i] < cfg.junk_threshold
        if not about_people and not is_venue[i]:
            r["status"] = "junk"
        elif blurry[i]:
            r["status"] = "blurry"
        elif not about_people:
            r["status"] = "venue"
        else:
            r["status"] = "good"

    good = [i for i, r in enumerate(rows) if r["status"] in ("good", "venue")]
    if good:
        pixels = np.array([r["pixels"] for r in rows], dtype=np.int64)
        for a, b in dedupe(vecs[good], score[good], pixels[good], cfg.dedupe_threshold).items():
            if a != b:
                rows[good[a]].update(status="duplicate", duplicate_of=rows[good[b]]["path"].name)
        unique = [i for i in good if rows[i]["status"] == "good"]
        picks = mmr(vecs[unique], score[unique], cfg.top_k, cfg.mmr_lambda)
        for rank, j in enumerate(picks, 1):
            rows[unique[j]].update(status="picked", rank=rank)

    speed = {"new_photos": new, "seconds": round(seconds, 1)}  # cached photos are not timed
    return write_results(rows, failed, out, folder, speed)


def write_results(rows, failed, out, folder, speed):
    status = Counter(r["status"] for r in rows)
    flagged = status["junk"] + status["blurry"]
    summary = {
        "photos_analysed": len(rows),
        "could_not_open": [f"{p.name} ({e})" for p, e in failed],
        "auto_flagged_junk": flagged,
        "auto_flagged_percent": round(100 * flagged / len(rows), 1),
        "venue_photos_kept": status["venue"],
        "duplicates_removed": status["duplicate"],
        "total_flagged_percent": round(  # junk + blurry + duplicates
            100 * (flagged + status["duplicate"]) / len(rows), 1),
        "speed": speed,
        "sources": dict(Counter(r["source"] for r in rows)),
        "picks": [r["path"].name for r in sorted(
            (r for r in rows if r["status"] == "picked"), key=lambda r: r["rank"])],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                      encoding="utf-8")

    cols = ["file", "status", "rank", "score", "no_people", "label", "aesthetic",
            "sharpness", "source", "taken", "pixels", "duplicate_of", "key"]
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            row = {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}
            w.writerow({**row, "file": r["path"].relative_to(folder).as_posix()})

    write_gallery(rows, summary, out)
    return summary


def write_gallery(rows, summary, out):
    titles = [("picked", "Top picks"), ("good", "Good, not picked"),
              ("venue", "Venue and branding (kept)"),
              ("duplicate", "Duplicates"), ("blurry", "Blurry"), ("junk", "Junk")]
    parts = []
    for status, title in titles:
        group = [r for r in rows if r["status"] == status]
        group.sort(key=lambda r: r.get("rank", 0) or -r["score"])
        cards = "".join(
            f'<figure><img loading="lazy" src="thumbs/{r["key"]}.jpg" alt="">'
            f'<figcaption><b>{html.escape(r["path"].name)}</b><br>'
            f'score {r["score"]:.2f}, no people {r["no_people"]:.2f}, '
            f'sharp {r["sharpness"]:.2f}<br>{r["label"]}, {r["source"]}</figcaption></figure>'
            for r in group)
        parts.append(f"<h2>{title} ({len(group)})</h2><div class=grid>{cards}</div>")
    (out / "gallery.html").write_text(
        "<!doctype html><meta charset=utf-8><title>Photo curation results</title>"
        "<meta name=viewport content='width=device-width'><style>"
        "body{font:15px system-ui;margin:24px;background:#fff;color:#222}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:16px}"
        "figure{margin:0}img{width:100%;height:180px;object-fit:contain;background:#eee}"
        "figcaption{font-size:13px;line-height:1.4;overflow-wrap:anywhere}</style>"
        f"<h1>{summary['photos_analysed']} photos, "
        f"{summary['auto_flagged_percent']}% flagged as junk or blurry</h1>"
        + "".join(parts), encoding="utf-8")
