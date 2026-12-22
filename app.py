"""Demo web app. Run: python app.py, then open http://127.0.0.1:8000"""
import os
import shutil
import tempfile
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from curator.config import Config
from curator.ingest import IMG_EXT, RAW_EXT
from curator.pipeline import run

MAX_FILES = 300
HOME = """<!doctype html><meta charset=utf-8><title>Photo Curator</title>
<meta name=viewport content="width=device-width">
<style>body{font:18px system-ui;max-width:560px;margin:12vh auto;padding:0 16px;color:#222;background:#fff}
button{font:inherit;padding:12px 20px;margin-top:20px}</style>
<h1>Photo Curator</h1><p>Choose up to 300 event photos to get the best 6.</p>
<form action=/curate method=post enctype=multipart/form-data
 onsubmit="go.disabled=true;go.textContent='Working, please wait...'">
<input type=file name=photos multiple required aria-label="Photos"><br>
<button id=go>Find the best photos</button></form>"""


def create_app(model, cfg, results_dir):
    app = FastAPI(title="Photo Curator")
    results_dir = Path(results_dir)
    app.mount("/results", StaticFiles(directory=results_dir), name="results")

    @app.get("/", response_class=HTMLResponse)
    def home():
        return HOME

    @app.post("/curate")
    def curate(photos: list[UploadFile] = File(...)):
        if len(photos) > MAX_FILES:
            raise HTTPException(400, f"Please send at most {MAX_FILES} photos")
        job = uuid.uuid4().hex
        with tempfile.TemporaryDirectory() as tmp:  # originals are deleted afterwards
            saved = 0
            for i, up in enumerate(photos):
                name = Path((up.filename or "").replace("\\", "/")).name
                if Path(name).suffix.lower() not in IMG_EXT | RAW_EXT:
                    continue
                folder = Path(tmp) / str(i)  # own folder, so equal names do not clash
                folder.mkdir()
                with open(folder / name, "wb") as f:
                    shutil.copyfileobj(up.file, f)
                saved += 1
            if not saved:
                raise HTTPException(400, "No supported photos in this upload")
            try:
                run(tmp, results_dir / job, cfg, model)
            except SystemExit as e:
                raise HTTPException(400, str(e))
        return RedirectResponse(f"/results/{job}/gallery.html", status_code=303)

    return app


if __name__ == "__main__":
    import uvicorn

    from curator.clip_model import ClipModel

    cfg = Config()
    out = Path("output/web")
    out.mkdir(parents=True, exist_ok=True)
    print("Loading CLIP...")
    app = create_app(ClipModel(cfg.model_name, cfg.pretrained), cfg, out)
    uvicorn.run(app, host=os.getenv("HOST", "127.0.0.1"), port=8000)
