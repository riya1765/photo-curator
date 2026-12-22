"""Collect what the server needs in one folder: smaller photos, results and face models.

    python make_web_copy.py photos [more photo folders] [--out output] [--to web]

Photos become JPG files of at most 1600 pixels without EXIF, so no GPS position leaves this
computer. The originals are only read. Photos copied before are skipped.
"""
import argparse
import shutil
from pathlib import Path

from curator.ingest import find_file, load_image
from store import FileStore

RESULTS = ["results.csv", "places.json", "faces.npz", "groups.json", "people.json"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--out", default="output")
    ap.add_argument("--to", default="web")
    a = ap.parse_args()
    out, to = Path(a.out), Path(a.to)
    rows = [r for r in FileStore(out).rows()[0] if r["status"] not in ("junk", "blurry")]
    for n, r in enumerate(rows, 1):
        copy = to / "photos" / f"{r['file']}.jpg"
        path = find_file(a.folders, r["file"])
        if not copy.exists() and path:
            copy.parent.mkdir(parents=True, exist_ok=True)
            tmp = copy.with_suffix(".part")
            load_image(path, 1600)[0].save(tmp, "JPEG", quality=82)
            tmp.replace(copy)
        if n % 100 == 0:
            print(f"  {n}/{len(rows)} photos")
    (to / "output").mkdir(parents=True, exist_ok=True)
    for name in RESULTS:
        if (out / name).exists():
            shutil.copy2(out / name, to / "output" / name)
    for folder in ("cache", "face_tiles"):
        if (out / folder).exists():
            shutil.copytree(out / folder, to / "output" / folder, dirs_exist_ok=True)
    shutil.copytree("models", to / "models", dirs_exist_ok=True)
    size = sum(f.stat().st_size for f in to.rglob("*") if f.is_file())
    print(f"{len(rows)} photos ready in {to}, {size / 1e6:.0f} MB")
