"""Best group photos: level, centred, sharp, and people standing in order.

Every photo is measured once. Choosing is then only sorting, so the wishes (how many
people, which camera, which city) can change without looking at the photos again.
"""
import cv2
import numpy as np

from .vectors import mean_vector, softmax

MESH = "face_landmark.tflite"   # 468 points on a face, from MediaPipe, run by OpenCV
CROP = 192                      # the size this model wants
MAIN_FACE = 0.4                 # compared with the largest face: smaller ones are background
SMALLEST = 36                   # pixels, in the high-resolution photo
MOST_PEOPLE = 25
LEFT_EYE, RIGHT_EYE = [33, 160, 158, 133, 153, 144], [362, 385, 387, 263, 373, 380]

# Limits, set by looking at the 144 faces of 1,980 that scored lowest. They also flag some
# open eyes: with hundreds of photos to choose from, that is better than a closed eye.
FACE_SURE = 12                  # the model's own score that it really sees a face
FACING = 0.30                   # nose this far off the middle between the eyes: turned away
EYES_NARROW = 0.155             # eye height divided by eye width
EYES_CLIP = -0.022              # closer to "closed eyes" than to "open eyes"
OFF_CENTRE, TILTED, NEAR_EDGE = 0.07, 2.0, 0.015
MESSY, DULL, DARK = 0.5, 0.3, 110

OPEN = ["a close-up photo of open eyes", "eyes looking at the camera",
        "a person with their eyes open"]
CLOSED = ["a close-up photo of closed eyes", "a person blinking with eyes shut",
          "a person with their eyes closed"]
POSED = ["a group photo of people standing together and posing for the camera",
         "an audience sitting in a hall", "a person speaking on a stage",
         "people talking to each other and not looking at the camera"]


def main_faces(boxes):
    """Numbers of the faces that matter: not the small ones far behind."""
    height = np.asarray(boxes)[:, 3]
    return np.where((height >= MAIN_FACE * height.max()) & (height >= SMALLEST))[0]


def order(boxes):
    """1 = people stand in neat rows with even gaps, 0 = scattered. From face positions only.

    Tries 1, 2 and 3 rows and keeps the best. Being uneven inside a row, uneven gaps
    and very different face sizes (people at different distances) all cost points.
    """
    b = np.asarray(boxes, float)
    x, y, h = b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2, float(np.median(b[:, 3]))
    down, tries = np.argsort(y), []
    for rows in (1, 2, 3):
        if rows > 1 and len(b) < 3 * rows:
            break
        # Cut between the people with the largest height difference
        gaps = np.diff(y[down])
        cuts = np.sort(np.argsort(-gaps)[:rows - 1]) + 1
        parts = np.split(down, cuts)
        if min(len(p) for p in parts) < 2:
            continue
        rough, gap_rough = [], []
        for p in parts:
            p = p[np.argsort(x[p])]
            # A row may slope or curve a little: compare with a straight line
            line = np.polyval(np.polyfit(x[p], y[p], 1), x[p]) if len(p) > 2 else y[p].mean()
            rough.extend(np.abs(y[p] - line) / h)
            if len(p) > 2:
                gap = np.diff(x[p])
                gap_rough.append(gap.std() / (gap.mean() + 1e-6))
        straight = 1 - min(float(np.mean(rough)) / 0.6, 1)
        even = 1 - min(float(np.mean(gap_rough)) / 0.9, 1) if gap_rough else 0.5
        tries.append(0.5 * straight + 0.5 * even - 0.08 * (rows - 1))
    same_size = 1 - min(float(b[:, 3].std() / b[:, 3].mean()) / 0.4, 1)
    return round(0.75 * max(tries, default=0) + 0.25 * same_size, 3)


def light(small, boxes, side):
    """Brightness of the lighter parts of the group (0 to 255), from a small copy.

    Uses clothes and background around the people too, not the skin alone: a face
    can be naturally dark in a perfectly lit photo. `side`: longer side of the
    picture that the boxes belong to.
    """
    gray = np.asarray(small.convert("L"))
    b = np.asarray(boxes, float) * max(gray.shape) / side
    top, left = max(int(b[:, 1].min()), 0), max(int(b[:, 0].min()), 0)
    low, right = int((b[:, 1] + 4 * b[:, 3]).max()) + 1, int((b[:, 0] + b[:, 2]).max()) + 1
    return round(float(np.percentile(gray[top:low, left:right], 90)), 1)


def eye_shape(points, eye):
    p = points[eye]
    tall = np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])
    return float(tall / (2 * np.linalg.norm(p[0] - p[3]) + 1e-6))


def eye_strip(crop, points):
    """The two eyes only, turned level, on a square picture for CLIP."""
    a, b = points[33], points[263]
    (dx, dy), mid = b - a, (a + b) / 2
    turn = cv2.getRotationMatrix2D((float(mid[0]), float(mid[1])),
                                   float(np.degrees(np.arctan2(dy, dx))),
                                   200 / (float(np.hypot(dx, dy)) + 1e-6))
    turn[:, 2] += np.array([128, 64]) - mid
    strip = cv2.warpAffine(crop, turn, (256, 128), flags=cv2.INTER_CUBIC)
    return np.pad(strip, ((64, 64), (0, 0), (0, 0)), mode="edge")


class FaceCheck:
    def __init__(self, mesh_file, clip):
        self.net = cv2.dnn.readNetFromTFLite(str(mesh_file))
        self.clip = clip
        self.eyes = np.stack([mean_vector(clip.embed_texts(t)) for t in (OPEN, CLOSED)])

    def look(self, pixels, boxes):
        """Count people who face the camera and people whose eyes may be closed."""
        from PIL import Image
        facing, narrow, strips = 0, 0, []
        for x, y, w, h in boxes:
            side = 1.5 * max(w, h)
            k = CROP / side
            cut = np.float64([[k, 0, -(x + w / 2 - side / 2) * k],
                              [0, k, -(y + h / 2 - side / 2) * k]])
            crop = cv2.warpAffine(pixels, cut, (CROP, CROP),
                                  flags=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
            self.net.setInput(cv2.dnn.blobFromImage(crop, 1 / 255))
            out = self.net.forward(self.net.getUnconnectedOutLayersNames())
            points = max(out, key=np.size).reshape(-1, 3)[:, :2]
            sure = float(min(out, key=np.size).ravel()[0])
            a, b = points[33], points[263]
            turned = abs(points[1, 0] - (a[0] + b[0]) / 2) / (abs(b[0] - a[0]) + 1e-6)
            if sure < FACE_SURE or turned > FACING:
                continue
            facing += 1
            if (eye_shape(points, LEFT_EYE) + eye_shape(points, RIGHT_EYE)) / 2 < EYES_NARROW:
                narrow += 1
            else:
                strips.append(Image.fromarray(eye_strip(crop, points)))
        if strips:
            s = self.clip.embed_images(strips) @ self.eyes.T
            narrow += int((s[:, 0] - s[:, 1] < EYES_CLIP).sum())
        return facing, narrow


def tilt(pixels):
    """How many degrees the camera was turned, from walls, door frames and stage edges.
    None when there are too few straight lines to tell."""
    gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    k = 1000 / max(gray.shape)
    gray = cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    lines = cv2.HoughLinesP(cv2.Canny(gray, 60, 160), 1, np.pi / 720, 80,
                            minLineLength=110, maxLineGap=6)
    if lines is None:
        return None
    x1, y1, x2, y2 = np.asarray(lines, float).reshape(-1, 4).T
    angle, length = np.degrees(np.arctan2(y2 - y1, x2 - x1)), np.hypot(x2 - x1, y2 - y1)
    # Upright lines only: floor and stage edges slope when seen from the side
    off = (angle % 180) - 90
    near = np.abs(off) < 12
    if length[near].sum() < 500:
        return None
    order = np.argsort(off[near])
    total = np.cumsum(length[near][order])
    return float(off[near][order][np.searchsorted(total, total[-1] / 2)])


def measure(pixels, boxes, check):
    height, width = pixels.shape[:2]
    boxes = np.asarray(boxes, float)[main_faces(boxes)]
    left, right = boxes[:, 0].min(), (boxes[:, 0] + boxes[:, 2]).max()
    facing, closed = check.look(pixels, boxes)
    lean = tilt(pixels)
    return {"people": len(boxes), "facing": facing, "closed": closed,
            "off_centre": round(float((left + right) / 2 / width - 0.5), 3),
            "edge": round(float(min(left, width - right) / width), 3),
            "tilt": None if lean is None else round(lean, 1)}


def posed(photo_vecs, clip):
    """Chance that people pose for the photo, and are not an audience or a talk."""
    return softmax(100 * photo_vecs @ clip.embed_texts(POSED).T)[:, 0]


def problems(r):
    """What is wrong with this photo, in words. Empty for a very good one."""
    found = []
    if abs(r["off_centre"]) > OFF_CENTRE:
        found.append("group is not in the centre")
    if r["edge"] < NEAR_EDGE:
        found.append("someone is at the very edge")
    if r["tilt"] is not None and abs(r["tilt"]) > TILTED:
        found.append(f"camera tilted {abs(r['tilt']):.0f} degrees")
    if r["order"] < MESSY:
        found.append("people are not in order")
    if min(r["sharp"], r["aesthetic"]) < DULL:
        found.append("picture quality is low")
    if r["light"] is not None and r["light"] < DARK:
        found.append("too dark")
    return found + wrong_kind(r)


def wrong_kind(r):
    """Reasons why this is no group photo at all, such as a talk or faces on a screen."""
    found = []
    if r["posed"] < 0.5:
        found.append("may not be a posed group photo")
    if r["facing"] < 0.75 * r["people"]:
        found.append("many people look away")
    return found


def notes(r):
    """Small things worth a look, which do not rule a photo out."""
    if r["closed"]:
        return [f"{r['closed']} may have closed eyes"]
    return []


def score(r):
    n = r["people"]
    level = 1 - min(abs(r["tilt"]) / 5, 1) if r["tilt"] is not None else 0.5
    return (2.5 * r["order"] + 1.5 * level + 1.5 * (1 - min(abs(r["off_centre"]) / 0.15, 1))
            + r["aesthetic"] + r["sharp"] + 1.5 * r["posed"] + r["facing"] / n
            + 0.5 * (1 - r["closed"] / n) + 0.6 * (r["source"] in ("dslr", "iphone")))


def same_people(a, b):
    """Shared people divided by all people in the two photos."""
    a, b = set(a), set(b)
    return len(a & b) / max(len(a | b), 1)


def best(rows, vecs, count=5, least=4, cameras=(), city="", skip=(), weak=False):
    """The best photos. Gives fewer than `count` rather than filling up with bad ones.

    1. Photos without problems, each showing different people
    2. If more are wanted: other good shots of the same people, marked "again"
    3. Only if `weak`: photos with one small problem

    rows: measurements, vecs: {file: photo vector}, skip: files nobody wants to see
    """
    fit = [r for r in rows if r["people"] >= least and r["file"] not in skip
           and city in ("", r["city"]) and (not cameras or r["source"] in cameras)]
    fit.sort(key=lambda r: -score(r))
    good = [r for r in fit if not problems(r)]
    small = [r for r in fit if len(problems(r)) == 1 and not wrong_kind(r)] if weak else []
    chosen, used = [], set()

    def take(candidates, alike, again):
        for r in candidates:
            if len(chosen) >= count:
                return
            if r["file"] in used or any(vecs[r["file"]] @ vecs[c["file"]] >= alike
                                        for c in chosen):
                continue
            seen = any(same_people(r["who"], c["who"]) >= 0.5 for c in chosen)
            if seen and not again:
                continue
            used.add(r["file"])
            chosen.append({**r, "problems": problems(r), "notes": notes(r), "again": seen,
                           "score": round(score(r), 2)})

    take(good, 0.93, False)
    take(good, 0.97, True)
    take(small, 0.93, False)
    return chosen
