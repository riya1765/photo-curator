"""Face search demo: a guest scans their face and gets their own photos.

Sure matches come first, then look-alikes for the guest to check by eye.

1. python guest.py index photos [more photo folders]
2. python guest.py serve photos [more photo folders]
Then open http://127.0.0.1:8200

Selfies stay in memory for the search and are never written to disk.
"""
import io
import os
import secrets
import sys
import threading
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse, Response
from PIL import Image, ImageOps

from curator.faces import (BIG_SIDE, GUEST_LEAD, GUEST_LIMIT, FaceEngine, build_index, find_by_picture,
                           group_faces, live_check, might_be)
from curator.hide import blur_faces
from curator.ingest import find_file, load_image
from curator.vectors import mean_vector
from store import FileStore, open_store
from team import add_team_routes

VISIT_SECONDS = 30 * 60
CHALLENGE_SECONDS = 2 * 60
TRIES, TRY_SECONDS = 8, 10 * 60
MAX_SELFIE = 8_000_000
VENUE_PHOTOS = 4
MAYBE_PHOTOS = 100    # look-alikes shown for the guest to check, on your own computer
SHARED_MAYBE = 12     # the same when the app is shared with a link
NEARBY_PHOTOS = 20    # of those, photos taken just before or after a sure one
FRAMES = 4
LOCAL = ("127.0.0.1", "localhost", "testserver")


def add_groups(out):
    path = Path(out) / "faces.npz"
    with np.load(path) as z:
        vecs, owner, box = z["vecs"], z["owner"], z["box"]
        scanned = z["scanned"] if "scanned" in z.files else np.unique(owner)
    where = FileStore(out).rows()[1]
    group = group_faces(vecs, owner, [where.get(f, ("", ""))[0] for f in owner.tolist()],
                        box[:, 2:].min(axis=1))
    np.savez(path, vecs=vecs, owner=owner, box=box, group=group,
             scanned=scanned)


def create_guest_app(engine, out, roots, now=time.time, code="",
                     maybe_photos=None, team=False, team_code="", https=False, blur=False):
    """code: secret for guests. team_code: secret that also opens the team page. Without a
    team_code, the team page (team=True) works on this computer only. blur hides every face
    except the guest's own, for screenshots."""
    store = open_store(out)
    rows, where = store.rows()
    vecs, owner, group, box = store.faces()
    if maybe_photos is None:
        maybe_photos = SHARED_MAYBE if code else MAYBE_PHOTOS
    city_of_face = [where.get(f, ("", ""))[0] for f in owner]
    order = sorted(where)                      # file names follow the shooting order
    spot = {f: i for i, f in enumerate(order)}
    faces_in = {}
    for i, f in enumerate(owner):
        faces_in.setdefault(f, []).append(i)
    challenges, visits, tries = {}, {}, {}
    lock = threading.Lock()
    app = FastAPI(title="Find my photos", docs_url=None, redoc_url=None, openapi_url=None)

    def same(a, b):
        return bool(b) and secrets.compare_digest(a.encode(), b.encode())

    def is_code(text):
        return same(text, code) or same(text, team_code)

    def is_team(request):
        """The team page: with the team code, or without any code on this computer."""
        if team_code:
            return same(request.cookies.get("code", ""), team_code)
        return team and request.url.hostname in LOCAL

    @app.middleware("http")
    async def only_with_code(request: Request, call_next):
        """With a code set, nothing opens unless the visitor came through the full link."""
        if code:
            given = request.query_params.get("code", "")
            if request.url.path == "/" and is_code(given):
                reply = RedirectResponse("/")  # takes the code out of the address bar
                reply.set_cookie("code", given, max_age=VISIT_SECONDS * 4, httponly=True,
                                 samesite="lax", secure=https)
                return reply
            if not is_code(request.cookies.get("code", "")):
                return PlainTextResponse("Please open the full link you were sent.", 403)
        reply = await call_next(request)
        reply.headers["X-Robots-Tag"] = "noindex, nofollow"
        reply.headers["Referrer-Policy"] = "no-referrer"
        return reply

    def tidy():
        for store in (challenges, visits):
            for k in [k for k, v in store.items() if v["until"] < now()]:
                del store[k]

    @app.get("/", response_class=HTMLResponse)
    def home():
        return (Path(__file__).parent / "guest.html").read_text(encoding="utf-8")

    @app.get("/api/start")
    def start():
        with lock:
            tidy()
            token = secrets.token_urlsafe(24)
            direction = secrets.choice([-1, 1])
            challenges[token] = {"until": now() + CHALLENGE_SECONDS, "direction": direction}
        return {"token": token, "direction": direction, "places": sorted(set(where.values()))}

    @app.post("/api/find")
    def find(request: Request, token: str = Form(), consent: str = Form(""),
             city: str = Form(""), event: str = Form(""),
             frames: list[UploadFile] = File()):
        if consent != "yes":
            raise HTTPException(400, "Please agree to the face scan first")
        with lock:
            tidy()
            ip = request.client.host if request.client else ""
            recent = [t for t in tries.get(ip, []) if t > now() - TRY_SECONDS]
            if len(recent) >= TRIES:
                raise HTTPException(429, "Too many tries. Please wait 10 minutes")
            tries[ip] = recent + [now()]
            challenge = challenges.pop(token, None)  # works only once
        if challenge is None:
            raise HTTPException(400, "This took too long. Please try again")

        if len(frames) != FRAMES:
            raise HTTPException(400, "Please take all four pictures")
        scans = []
        for up in frames:
            data = up.file.read(MAX_SELFIE + 1)
            if len(data) > MAX_SELFIE:
                raise HTTPException(400, "The picture is too large")
            try:
                img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
            except Exception:
                raise HTTPException(400, "The picture could not be read")
            img.thumbnail((1024, 1024))
            with lock:  # OpenCV's detector must not be used by two people at once
                scans.append(engine.faces(img))
        problem = live_check(scans, challenge["direction"])
        if problem:
            raise HTTPException(400, problem)

        selfies = [f[0]["vec"] for f in scans]
        # A guest may not be in the photos at all, so the match must be very clear
        mine = [f for f, _ in find_by_picture(mean_vector(np.stack(selfies)), vecs, owner, group,
                                              GUEST_LIMIT, GUEST_LEAD)]
        with lock:
            return new_visit(selfies, mine, city, event)

    def note(token, **what):
        """One line per search or answer, so mistakes can be counted and traced later."""
        store.add_event({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "visit": token[:8], **what})

    def new_visit(refs, mine, city="", event="", only="", how="guest"):
        """`only` leaves out every photo from other cities (team page)."""
        token = secrets.token_urlsafe(24)
        visit = {"until": now() + VISIT_SECONDS, "files": [], "refs": list(refs),
                 "base": len(refs), "city": city, "event": event, "only": only, "how": how, "mine": [],
                 "no": set()}
        for f in mine:
            accept(visit, f)
        visits[token] = visit
        d = page(visit)
        note(token, did="search", how=how, city=only or city, sure=len(d["mine"]),
             maybe=len(d["maybe"]))
        return {"visit": token, **d}

    def accept(visit, file):
        """Add a photo to the guest's own ones and learn their face from it."""
        if file in visit["mine"]:
            return
        visit["mine"].append(file)
        if faces_in.get(file):
            theirs = np.stack(visit["refs"]).mean(axis=0)
            visit["refs"].append(vecs[max(faces_in[file], key=lambda i: vecs[i] @ theirs)])

    def page(visit):
        """Photo numbers for the three lists. Only numbered photos can be opened."""
        mine = visit["mine"]
        if visit["event"]:  # the chosen event comes first; the rest is still shown
            mine = sorted(mine, key=lambda f: where[f] != (visit["city"], visit["event"]))
        skip = set(mine) | visit["no"]
        if visit["only"]:
            skip |= {f for f in where if where[f][0] != visit["only"]}
        nearby = []         # the guest may be there with their back to the camera
        for f in mine:
            for k in (1, -1, 2, -2):
                other = spot[f] + k
                if 0 <= other < len(order) and where[order[other]] == where[f] \
                        and order[other] not in skip and order[other] not in nearby:
                    nearby.append(order[other])
        nearby = nearby[:min(NEARBY_PHOTOS, maybe_photos)]
        # On a shared link, somebody who was not found must not browse photos of others
        stranger = code and visit["how"] == "guest" and not mine
        alike = [] if stranger else might_be(
            visit["refs"], vecs, owner, city_of_face, visit["city"], skip | set(nearby),
            maybe_photos - len(nearby))
        # Venue photos: from the events where this guest was actually found
        been = {where[f] for f in mine}
        venue = [r["file"] for r in rows if r["status"] == "venue" and where[r["file"]] in been
                 and r["file"] not in skip][:VENUE_PHOTOS]
        # Nearby photos first: face search cannot find someone whose face is hidden
        maybe = [f for f in nearby + alike if f not in venue]

        def numbers(files):
            for f in files:
                if f not in visit["files"]:
                    visit["files"].append(f)
            return [visit["files"].index(f) for f in files]

        return {"mine": numbers(mine), "maybe": numbers(maybe), "venue": numbers(venue)}

    @app.post("/api/answer/{token}/{n}/{answer}")
    def answer(token: str, n: int, answer: str):
        with lock:
            tidy()
            visit = visits.get(token)
            if visit is None or not 0 <= n < len(visit["files"]) or answer not in ("yes", "no"):
                raise HTTPException(404, "This photo is not available")
            file = visit["files"][n]
            # The file name says who was where, so it is kept for the team's searches only
            note(token, did="answer", photo=n, answer=answer,
                 was="sure" if file in visit["mine"] else "maybe",
                 **({} if visit["how"] == "guest" else {"file": file}))
            if answer == "yes":
                visit["no"].discard(file)
                accept(visit, file)
            else:
                visit["no"].add(file)
                if file in visit["mine"]:  # forget what this photo taught
                    visit["mine"].remove(file)
                    kept, visit["mine"], visit["refs"] = visit["mine"], [], visit["refs"][:visit["base"]]
                    for f in kept:
                        accept(visit, f)
            return page(visit)

    def show(file, path, side, visit=None):
        """Load a photo for the page, with the faces blurred if that is switched on."""
        if not blur:
            return load_image(path, side)[0]
        img, own = load_image(path, BIG_SIDE)[0], None
        mine = faces_in.get(file, [])
        if mine and visit and visit["how"] == "guest":
            face = np.stack(visit["refs"]).mean(axis=0)
            own = max(mine, key=lambda i: vecs[i] @ face)
            if vecs[own] @ (face / np.linalg.norm(face)) < 0.5:
                own = None
        img = blur_faces(img, [box[i] for i in mine if i != own], [] if own is None else [box[own]])
        img.thumbnail((side, side))
        return img

    @app.get("/photo/{visit}/{n}")
    def photo(visit: str, n: int, size: str = "small"):
        with lock:
            tidy()
            v = visits.get(visit)
        if v is None or not 0 <= n < len(v["files"]):
            raise HTTPException(404, "This photo is not available")
        file = v["files"][n]
        path = find_file(roots, file)
        if path is None:
            raise HTTPException(404, "This photo is not available")
        img = show(file, path, 2400 if size == "large" else 500, v)
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=90 if size == "large" else 80)  # no EXIF, so no GPS
        return Response(buf.getvalue(), media_type="image/jpeg",
                        headers={"Cache-Control": "private, no-store"})

    if team or team_code:
        add_team_routes(app, engine, store, out, roots, vecs, owner, group, box, city_of_face,
                        new_visit, visits, lock, is_team, on_server=bool(team_code),
                        show=show, blur=blur)

    @app.get("/api/team")
    def has_team(request: Request):
        return {"team": is_team(request)}

    @app.post("/api/finish/{visit}")
    def finish(visit: str):
        with lock:
            visits.pop(visit, None)
        return {"ok": True}

    return app


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("index", "serve"):
        raise SystemExit(__doc__)
    mode, folders = sys.argv[1], sys.argv[2:]
    face_engine = FaceEngine("models")
    OUT = os.getenv("PHOTO_OUT", "output")
    if mode == "index":
        wanted = [r["file"] for r in FileStore(OUT).rows()[0] if r["status"] != "junk"]
        count, lost = build_index(face_engine, wanted, folders, f"{OUT}/faces.npz")
        if not count:
            raise SystemExit("No faces found in these photos")
        print(f"{count} faces saved, {lost} photos not found. Grouping them...")
        add_groups(OUT)
    else:
        import uvicorn

        host, shared = os.getenv("HOST", "127.0.0.1"), os.getenv("GUEST_CODE", "")
        if host != "127.0.0.1" and not shared:
            raise SystemExit("Set GUEST_CODE before opening the app to other computers")
        most = os.getenv("MAYBE_PHOTOS")
        guest_app = create_guest_app(
            face_engine, OUT, folders, code=shared, team=not shared,
            team_code=os.getenv("TEAM_CODE", ""), https=bool(os.getenv("HTTPS_ONLY")),
            maybe_photos=int(most) if most else None,
            blur=bool(os.getenv("BLUR_FACES")))
        print("Open http://127.0.0.1:8200", flush=True)
        # Behind Caddy, the visitor's real address comes in a header
        uvicorn.run(guest_app, host=host, port=8200, log_level="warning",
                    forwarded_allow_ips=os.getenv("PROXY", "127.0.0.1"))
