"""Label studio: make your own folders and teach them by example.

Run: python studio.py photos [more photo folders]
Then open http://127.0.0.1:8100   (only this computer can open it)
Run main.py first, because the studio uses its results.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from curator.labels import LabelStore, export, place_of, rank_scores


class NewLabel(BaseModel):
    name: str
    text: str = ""


class Mark(BaseModel):
    label: str
    file: str
    answer: str  # yes, no or clear


def create_studio(out, roots, embed_text):
    out = Path(out)
    with open(out / "results.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    vecs = np.stack([np.load(out / "cache" / f"{r['key']}.npz")["vec"] for r in rows])
    index = {r["file"]: i for i, r in enumerate(rows)}
    places_file = out / "places.json"
    places = json.loads(places_file.read_text(encoding="utf-8")) if places_file.exists() else {}
    where = [place_of(r["file"], places) for r in rows]
    store = LabelStore(out / "labels.json")
    texts = {}

    app = FastAPI(title="Label studio")
    app.mount("/thumbs", StaticFiles(directory=out / "thumbs"), name="thumbs")

    def entry_of(label):
        if label not in store.labels:
            raise HTTPException(404, "No such label")
        return store.labels[label]

    @app.get("/", response_class=HTMLResponse)
    def home():
        return (Path(__file__).parent / "studio.html").read_text(encoding="utf-8")

    @app.get("/api/info")
    def info():
        return {"places": sorted(set(where)),
                "labels": {n: {"text": e["text"], "yes": len(e["yes"]), "no": len(e["no"])}
                           for n, e in store.labels.items()}}

    @app.post("/api/label")
    def label(new: NewLabel):
        try:
            return {"name": store.add(new.name, new.text)}
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.post("/api/mark")
    def mark(m: Mark):
        entry_of(m.label)
        if m.file not in index or m.answer not in ("yes", "no", "clear"):
            raise HTTPException(400, "Unknown photo or answer")
        store.mark(m.label, m.file, m.answer)
        return {"ok": True}

    @app.get("/api/photos")
    def photos(label: str = "", city: str = "", event: str = "", view: str = "suggest",
               limit: int = 60):
        entry = entry_of(label) if label else {"text": "", "yes": [], "no": []}
        yes, no = set(entry["yes"]), set(entry["no"])
        text = entry["text"]
        if text and text not in texts:
            texts[text] = embed_text(text)
        score = rank_scores(vecs, [index[f] for f in yes if f in index],
                            [index[f] for f in no if f in index], texts.get(text))
        found = []
        for i in np.argsort(-score, kind="stable"):
            r = rows[i]
            if (city and where[i][0] != city) or (event and where[i][1] != event):
                continue
            answer = "yes" if r["file"] in yes else "no" if r["file"] in no else ""
            if view == "approved" and answer != "yes":
                continue
            if view == "suggest" and (answer or r["status"] in ("junk", "blurry", "duplicate")):
                continue
            found.append({"file": r["file"], "key": r["key"], "answer": answer,
                          "place": " / ".join(where[i])})
        return {"total": len(found), "photos": found[:min(limit, 300)]}

    @app.post("/api/export")
    def do_export():
        copied, missing = export(store.labels, places, roots, "albums")
        return {"copied": copied, "missing": len(missing), "folder": str(Path("albums").resolve())}

    return app


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    import uvicorn

    from curator.clip_model import ClipModel
    from curator.config import Config

    cfg = Config()
    print("Loading CLIP...")
    clip = ClipModel(cfg.model_name, cfg.pretrained)
    studio = create_studio("output", sys.argv[1:], lambda t: clip.embed_texts([t])[0])
    print("Open http://127.0.0.1:8100")
    uvicorn.run(studio, host="127.0.0.1", port=8100, log_level="warning")
