"""Team page: find one person's photos without that person being there.

For the people who run the event and already have the whole album. It is only switched on
when the app runs on your own computer, never for a shared guest link: guests must prove
who they are with a live selfie.
"""
import base64
import io
import shutil
from pathlib import Path

import numpy as np
from fastapi import File, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, Response
from PIL import Image, ImageOps
from pydantic import BaseModel

from curator.faces import BIG_SIDE, GROUP_MIN, find_by_picture
from curator.groups import best
from curator.hide import blur_tile
from curator import ingest
from curator.ingest import load_image
from curator.labels import safe_name

MAX_UPLOAD = 20_000_000
PAGE = 60


class Pick(BaseModel):
    kind: str          # upload, group or name
    id: str
    face: int = 0
    city: str = ""     # empty: all cities


class Person(BaseModel):
    visit: str
    name: str


class Files(BaseModel):
    files: list[str]


def cut_face(img, box, side=160):
    x, y, w, h = (float(v) for v in box)
    m = 0.35 * max(w, h)
    face = img.crop((int(x - m), int(y - m), int(x + w + m), int(y + h + m)))
    out = io.BytesIO()
    face.resize((side, side)).save(out, "JPEG", quality=85)
    return out.getvalue()


def add_team_routes(app, engine, store, out, roots, vecs, owner, group, box, city, new_visit,
                    visits, lock, is_team, show, on_server=False, blur=False):
    out = Path(out)
    tiles = out / "face_tiles"
    uploads = {}
    city, group = np.asarray(city), np.asarray(group)
    ids, counts = np.unique(group, return_counts=True)
    # Most photographed people first. The tile shows the largest face of the group.
    people = []
    for g, n in sorted(zip(ids.tolist(), counts.tolist()), key=lambda x: -x[1]):
        if n >= GROUP_MIN:
            mine = np.where(group == g)[0]
            people.append({"id": g, "photos": n, "face": int(mine[box[mine, 2].argmax()]),
                           "city": str(city[mine[0]])})

    def find_file(file):
        return ingest.find_file(roots, file)

    groups = {}                      # measurements and photo vectors, read when first needed

    def group_rows():
        if not groups:
            rows, photo_vecs = store.groups()
            if not rows:
                raise HTTPException(404, "Group photos are not measured yet. Run groups.py")
            groups.update(rows=rows, vecs=photo_vecs)
        return groups["rows"]

    def find(picture, pick):
        here = city == pick.city if pick.city else np.ones(len(city), bool)
        files = [f for f, _ in find_by_picture(picture, vecs[here], np.asarray(owner)[here],
                                               group[here])]
        with lock:
            return new_visit([picture], files, only=pick.city, how=pick.kind)

    def own_computer():
        if on_server:
            raise HTTPException(400, "Folders can be made only on your own computer")

    def visit_of(token):
        if token not in visits:
            raise HTTPException(404, "This search has expired. Please search again")
        return visits[token]

    @app.middleware("http")
    async def only_the_team(request: Request, call_next):
        # Also stops other websites from reaching the page through the browser
        if "/team" in request.url.path and request.url.path != "/api/team" and not is_team(request):
            return Response("Not available", 403)
        return await call_next(request)

    @app.get("/team", response_class=HTMLResponse)
    def home():
        return (Path(__file__).parent / "team.html").read_text(encoding="utf-8")

    @app.get("/api/team/people")
    def list_people(start: int = 0, city: str = ""):
        some = [p for p in people if city in ("", p["city"])]
        return {"total": len(some), "people": some[max(start, 0):max(start, 0) + PAGE]}

    @app.get("/api/team/cities")
    def cities():
        return sorted(set(city.tolist()))

    @app.get("/api/team/face/{i}")
    def face(i: int):
        if not 0 <= i < len(owner):
            raise HTTPException(404, "No such face")
        tile = tiles / f"{i}.jpg"
        if not tile.exists():
            path = find_file(owner[i])
            if path is None:
                raise HTTPException(404, "Photo not found")
            tiles.mkdir(exist_ok=True)
            tile.write_bytes(cut_face(load_image(path, BIG_SIDE)[0], box[i]))
        if blur:
            buf = io.BytesIO()
            blur_tile(Image.open(tile)).save(buf, "JPEG")
            return Response(buf.getvalue(), media_type="image/jpeg")
        return Response(tile.read_bytes(), media_type="image/jpeg")

    @app.post("/api/team/upload")
    def upload(picture: UploadFile = File()):
        data = picture.file.read(MAX_UPLOAD + 1)
        if len(data) > MAX_UPLOAD:
            raise HTTPException(400, "The picture is too large")
        try:
            img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
        except Exception:
            raise HTTPException(400, "The picture could not be read")
        # Screenshots are often tiny; the detector needs some pixels to work with
        if max(img.size) < 640:
            k = 640 / max(img.size)
            img = img.resize((round(img.width * k), round(img.height * k)))
        img.thumbnail((1600, 1600))
        with lock:
            found = engine.faces(img)[:20]
        if not found:
            raise HTTPException(400, "No clear face found. Try a sharper picture of the face")
        uploads.clear()                      # only the latest picture is remembered
        uploads["last"] = [f["vec"] for f in found]
        return {"faces": ["data:image/jpeg;base64," + base64.b64encode(
            cut_face(img, f["box"])).decode() for f in found]}

    @app.post("/api/team/search")
    def search(pick: Pick):
        if pick.kind == "upload" and 0 <= pick.face < len(uploads.get("last", [])):
            return find(uploads["last"][pick.face], pick)
        if pick.kind == "group" and pick.id in {str(p["id"]) for p in people}:
            mean = vecs[group == int(pick.id)].mean(axis=0)
            return find(mean / np.linalg.norm(mean), pick)
        people_saved = store.people() if pick.kind == "name" else {}
        if pick.id in people_saved:
            return find(np.array(people_saved[pick.id], np.float32), pick)
        raise HTTPException(404, "Please choose again")

    @app.get("/api/team/names")
    def list_names():
        return sorted(store.people(), key=str.lower)

    @app.post("/api/team/save")
    def save(person: Person):
        try:
            name = safe_name(person.name)
        except ValueError as e:
            raise HTTPException(400, str(e))
        with lock:
            visit = visit_of(person.visit)
            refs = visit["refs"][visit["base"]:] or visit["refs"]
            mean = np.mean(refs, axis=0)
            store.save_person(name, (mean / np.linalg.norm(mean)).round(5).tolist())
        return {"name": name}

    @app.post("/api/team/forget")
    def forget(person: Person):
        with lock:
            store.forget_person(person.name)
        return {"ok": True}

    @app.get("/api/team/groups")
    def best_groups(count: int = 5, people: int = 4, camera: str = "", city: str = "",
                    weak: bool = False, skip: list[str] = Query([])):
        """The best group photos: level, centred, sharp, people in order."""
        rows = list(group_rows().values())
        return best(rows, groups["vecs"], min(max(count, 1), 50), people,
                    [c for c in camera.split(",") if c], city, set(skip), weak)

    @app.get("/api/team/group-photo")
    def group_photo(file: str, size: str = "small"):
        path = find_file(file) if file in group_rows() else None
        if path is None:
            raise HTTPException(404, "Photo not found")
        buf = io.BytesIO()
        show(file, path, 2400 if size == "large" else 700).save(buf, "JPEG", quality=88)
        return Response(buf.getvalue(), media_type="image/jpeg")

    @app.post("/api/team/group-folder")
    def group_folder(want: Files):
        own_computer()
        to = Path("albums") / "Best group photos"
        to.mkdir(parents=True, exist_ok=True)
        copied = 0
        for f in want.files:
            path = find_file(f) if f in group_rows() else None
            if path:
                shutil.copy2(path, to / f.replace("/", "_"))
                copied += 1
        return {"copied": copied, "folder": str(to.resolve())}

    @app.post("/api/team/folder")
    def folder(person: Person):
        """Copy the confirmed photos, in full quality, into albums/People/<name>."""
        own_computer()
        try:
            to = Path("albums") / "People" / safe_name(person.name)
        except ValueError as e:
            raise HTTPException(400, str(e))
        with lock:
            files = list(visit_of(person.visit)["mine"])
        to.mkdir(parents=True, exist_ok=True)
        copied = 0
        for f in files:
            path = find_file(f)
            # The place is part of the name, because cameras repeat file names
            if path:
                shutil.copy2(path, to / f.replace("/", "_"))
                copied += 1
        return {"copied": copied, "folder": str(to.resolve())}
