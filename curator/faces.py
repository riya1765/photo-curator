"""Find the photos that contain one person, using OpenCV's face models.

YuNet finds faces and 5 landmarks; SFace turns each face into a vector.
Two faces of the same person have a high cosine similarity.
"""
from pathlib import Path

import cv2
import numpy as np

from .ingest import load_image

DETECTOR = "face_detection_yunet_2023mar.onnx"
RECOGNISER = "face_recognition_sface_2021dec.onnx"
SIDE = 1600       # first look: good for normal and large faces
BIG_SIDE = 4000   # second look: small faces in group photos keep their detail
# The second look is only for crowds and unclear faces. Measured on 656 photos: this
# rule picks 39% of them and still finds 91% of the extra faces.
CROWD = 10        # people in the photo, or
UNCLEAR = 40      # pixels of the smallest face, in the first look
BIG_FACE = 400    # above this, the detector is more reliable at the smaller size
MIN_FACE = 24     # pixels; smaller faces have too little detail to compare

SAME_VISITOR = 0.30   # between the frames of one scan; side views score lower


class FaceEngine:
    def __init__(self, folder):
        paths = [Path(folder) / n for n in (DETECTOR, RECOGNISER)]
        for p in paths:
            if not p.exists():
                raise SystemExit(f"Missing {p}. See 'Running it' in README.md")
        self.detector = cv2.FaceDetectorYN.create(str(paths[0]), "", (320, 320), 0.8)
        self.recogniser = cv2.FaceRecognizerSF.create(str(paths[1]), "")

    def faces(self, img):
        """List of {box, vec, turn} for a Pillow image, largest face first."""
        bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        self.detector.setInputSize((bgr.shape[1], bgr.shape[0]))
        _, found = self.detector.detect(bgr)
        result = []
        for f in found if found is not None else []:
            if min(f[2], f[3]) < MIN_FACE:
                continue
            v = self.recogniser.feature(self.recogniser.alignCrop(bgr, f)).ravel()
            result.append({"box": f[:4], "vec": v / np.linalg.norm(v), "turn": head_turn(f)})
        return sorted(result, key=lambda r: -r["box"][2] * r["box"][3])


    def all_faces(self, img):
        """A quick look at every photo, and a second one in high resolution when it is
        a crowd or a face is unclear. The results of both looks are joined."""
        small = img.copy()
        small.thumbnail((SIDE, SIDE))
        zoom = max(img.size) / max(small.size)
        found = self.faces(small)
        for f in found:
            f["box"] = np.asarray(f["box"]) * zoom
        if zoom < 1.05 or not needs_second_look(found, zoom):
            return found
        for f in self.faces(img):
            twin = next((i for i, o in enumerate(found) if overlap(o["box"], f["box"]) > 0.4), None)
            if twin is None:
                found.append(f)
            elif min(f["box"][2:4]) < BIG_FACE:
                found[twin] = f      # the same face with more pixels
        return found


def needs_second_look(found, zoom):
    if not found:
        return False
    smallest = min(min(f["box"][2:4]) for f in found) / zoom
    return len(found) >= CROWD or smallest < UNCLEAR


def overlap(a, b):
    """Shared area of two boxes divided by their joint area, from 0 to 1."""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    shared = max(0, w) * max(0, h)
    return shared / (a[2] * a[3] + b[2] * b[3] - shared)


def head_turn(face):
    """About 0 facing the camera; negative or positive when the nose moves to the
    left or right of the picture. Landmarks: two eyes, then the nose tip."""
    eye1, eye2, nose = face[4:6], face[6:8], face[8:10]
    width = abs(eye2[0] - eye1[0]) + 1e-6
    return float((nose[0] - (eye1[0] + eye2[0]) / 2) / width)


def build_index(engine, files, roots, out):
    """Find the faces in all photos. Photos scanned before are not scanned again."""
    vecs, owner, box, missing, scanned = [], [], [], 0, []
    if Path(out).exists():
        with np.load(out) as z:
            vecs, owner, box = list(z["vecs"]), z["owner"].tolist(), list(z["box"])
            scanned = z["scanned"].tolist() if "scanned" in z.files else sorted(set(owner))
    files = sorted(set(files) - set(scanned))
    for n, file in enumerate(files, 1):
        path = next((Path(r) / file for r in roots if (Path(r) / file).exists()), None)
        if path is None:
            missing += 1
            continue
        scanned.append(file)
        for face in engine.all_faces(load_image(path, BIG_SIDE)[0]):
            vecs.append(face["vec"])
            owner.append(file)
            box.append(face["box"])
        if n % 50 == 0:
            print(f"  {n}/{len(files)} photos, {len(vecs)} faces")
    np.savez(out, vecs=np.array(vecs, np.float32).reshape(-1, 128 if not vecs else len(vecs[0])),
             owner=np.array(owner),
             box=np.array(box, np.float32).reshape(-1, 4), scanned=np.array(scanned))
    return len(vecs), missing


def group_faces(vecs, owner, city, size, limit=0.45):
    """Give every face a group number, so that one group is (mostly) one person.

    Repeatedly joins the two groups whose faces are most alike on average, until no
    pair is alike enough. Two faces in the same photo are never joined, because they
    must be different people. Each city is grouped separately.
    """
    owner, city = np.asarray(owner), np.asarray(city)
    label = np.arange(len(vecs))
    for c in set(city.tolist()):
        idx = np.where(city == c)[0]
        sim = (vecs[idx] @ vecs[idx].T).astype(np.float64)
        never = -9.0
        sim[owner[idx][:, None] == owner[idx][None]] = never
        count = np.ones(len(idx))
        member = np.arange(len(idx))
        while len(idx) > 1:
            i, j = divmod(int(sim.argmax()), len(idx))
            if sim[i, j] < limit:
                break
            row = (sim[i] * count[i] + sim[j] * count[j]) / (count[i] + count[j])
            row[(sim[i] == never) | (sim[j] == never)] = never
            count[i] += count[j]
            member[member == j] = i
            sim[i], sim[:, i] = row, row
            sim[i, i] = never
            sim[j], sim[:, j] = never, never
        label[idx] = idx[member]
    return remove_doubtful(vecs, label, np.asarray(size))


SMALL_FACE = 100               # pixels, in the high-resolution photo


def remove_doubtful(vecs, label, size, limit=0.58):
    """Take a small face out of its group if it is not close to the average of the
    others. Blurry audience faces look a bit like everyone, so they join by accident.
    Larger faces stay: a low score there is usually just a side view."""
    clean = label.copy()
    for g in np.unique(label):
        idx = np.where(label == g)[0]
        if len(idx) < 3:
            continue
        rest = vecs[idx].sum(axis=0) - vecs[idx]
        rest /= np.linalg.norm(rest, axis=1, keepdims=True)
        out = idx[((rest * vecs[idx]).sum(axis=1) < limit)
                  & (size[idx] < SMALL_FACE)]
        clean[out] = -1 - out            # a number no other face has
    return clean


GROUP_MIN = 3                  # smaller groups are searched photo by photo instead


# Search with one picture, over all cities: group average, lead over the next person,
# two groups being the same person, a loose face joining them, any face to the picture.
# Chosen on 200 people: 93% of their other photos found, 1.8 extra photos per search.
PICTURE_LIMIT, PICTURE_LEAD, PICTURE_SAME, PICTURE_JOIN, PICTURE_FACE = 0.55, 0.12, 0.7, 0.7, 0.3
PICTURE_ALONE = 0.65           # one face against the picture, when no group fits
# Guests scan themselves and may not be in the photos. Checked on 80 people: 99% of their
# photos found, and nothing shown for any of them after removing them from the album.
GUEST_LIMIT, GUEST_LEAD = 0.65, 0.15


def find_by_picture(picture, vecs, owner, group, limit=PICTURE_LIMIT, lead_limit=PICTURE_LEAD):
    """Find a person from one picture, for the team page. Returns [(file, similarity)].

    Compares the picture with the average of each person's faces, which is far more
    reliable than any single photo. The best person must also be clearly ahead of the
    second best. OpenCV's published limit for two photos (0.363) confused about 6% of
    different people here. Doubtful photos are left to might_be.
    """
    if not len(vecs):
        return []
    owner, group = np.asarray(owner), np.asarray(group)
    direct = vecs @ picture
    keep = direct >= PICTURE_ALONE
    names, counts = np.unique(group, return_counts=True)
    names = names[counts >= GROUP_MIN]
    if len(names):
        mean = np.stack([vecs[group == g].mean(axis=0) for g in names])
        mean /= np.linalg.norm(mean, axis=1, keepdims=True)
        score = mean @ picture
        top = int(score.argmax())
        same = mean @ mean[top] >= PICTURE_SAME
        lead = score[top] - (score[~same].max() if (~same).any() else 0)
        if score[top] >= limit and lead >= lead_limit:
            joined = (vecs @ mean[same].T).max(axis=1) >= PICTURE_JOIN
            keep = (np.isin(group, names[same]) | joined) & (direct >= PICTURE_FACE)
    best = {}
    for i in np.where(keep)[0]:
        best[str(owner[i])] = max(best.get(str(owner[i]), 0), float(direct[i]))
    return sorted(best.items(), key=lambda x: -x[1])


def might_be(refs, vecs, owner, city, named, skip, most=100, lowest=0.25):
    """Photos worth a human look, most similar first.

    `refs` are all known pictures of the guest (selfies and confirmed photos). A
    face is scored by its 3 closest refs, so a side view can match another side view
    even when it looks nothing like the frontal picture.
    """
    if not len(vecs):
        return []
    sims = np.sort(vecs @ np.stack(refs).T, axis=1)[:, -3:].mean(axis=1)
    sims = sims + 0.05 * (np.asarray(city) == named)   # a small push for the named city
    best = {}
    for i in np.argsort(-sims):
        file = str(owner[i])
        if sims[i] < lowest or len(best) >= most:
            break
        if file not in skip and file not in best:
            best[file] = float(sims[i])
    return list(best)


def live_check(frames, direction):
    """Camera frames: straight, turned one way, turned the other way, chin up.
    They must show one person who really turned their head in the asked order.
    Stops a printed photo or a downloaded picture. It does not stop a good video."""
    if any(len(f) != 1 for f in frames):
        return "Please make sure only your face is in every picture"
    front, one, two, _ = (f[0] for f in frames)
    if abs(front["turn"]) > 0.22:
        return "Please look straight at the camera for the first picture"
    if direction * (one["turn"] - front["turn"]) < 0.15 or \
            direction * (front["turn"] - two["turn"]) < 0.15:
        return "Please turn your head a little more, the way the arrows point"
    if any(front["vec"] @ f[0]["vec"] < SAME_VISITOR for f in frames[1:]):
        return "The pictures do not look like the same person"
    return ""
