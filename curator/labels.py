"""Your own labels ("Candid", "Founder speaking"), learned from examples.

CLIP itself is never retrained. Each label keeps the photos you said yes and no
to, and the ranking is recalculated from them, so it improves with every click.
"""
import json
import re
import shutil
from pathlib import Path

import numpy as np


def safe_name(text):
    """A label or place name that is also a valid Windows folder name."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", str(text))
    name = re.sub(r"\s+", " ", name).strip(" .")[:60]
    if not name or re.fullmatch(r"(?i)con|prn|aux|nul|com\d|lpt\d", name):
        raise ValueError("Please choose another name")
    return name


def place_of(file, places):
    """City and event from the folder path, or from places.json if listed there."""
    parts = Path(file).parts[:-1]
    for n in range(len(parts), 0, -1):
        key = "/".join(parts[:n])
        if key in places:
            return tuple(places[key])
    city = parts[0] if parts else "Unsorted"
    return city, parts[1] if len(parts) > 1 else "Unsorted"


def standardise(x):
    return (x - x.mean()) / (x.std() + 1e-9)


def rank_scores(vecs, yes, no, text_vec=None):
    """Higher = fits the label better.

    Examples: how much closer a photo is to the average "yes" than to the average
    "no" (or to the average photo while there is no "no" yet).
    Description: how well the photo matches the label's sentence. It leads at the
    start and fades out as examples come in.
    """
    score = np.zeros(len(vecs))
    if yes or no:
        middle = vecs.mean(axis=0)
        toward = vecs[yes].mean(axis=0) if yes else middle
        away = vecs[no].mean(axis=0) if no else middle
        score += standardise(vecs @ (toward - away))
    if text_vec is not None:
        score += standardise(vecs @ text_vec) * 3 / (3 + len(yes))
    return score


class LabelStore:
    def __init__(self, path):
        self.path = Path(path)
        self.labels = json.loads(self.path.read_text(encoding="utf-8")) \
            if self.path.exists() else {}

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")  # a crash must not lose your clicks
        tmp.write_text(json.dumps(self.labels, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    def add(self, name, text=""):
        name = safe_name(name)
        self.labels.setdefault(name, {"text": "", "yes": [], "no": []})
        if text.strip():
            self.labels[name]["text"] = text.strip()[:200]
        self.save()
        return name

    def mark(self, name, file, answer):
        entry = self.labels[name]
        for side in ("yes", "no"):
            if file in entry[side]:
                entry[side].remove(file)
        if answer in ("yes", "no"):
            entry[answer].append(file)
        self.save()


def export(labels, places, roots, dest):
    """Copy approved photos to dest/City/Event/Label. Originals are never touched."""
    copied, missing = 0, []
    for label, entry in labels.items():
        for file in entry["yes"]:
            source = next((Path(r) / file for r in roots if (Path(r) / file).exists()), None)
            if source is None:
                missing.append(file)
                continue
            city, event = (safe_name(p) for p in place_of(file, places))
            folder = Path(dest) / city / event / safe_name(label)
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / source.name
            if not target.exists():
                shutil.copy2(source, target)
                copied += 1
    return copied, missing
