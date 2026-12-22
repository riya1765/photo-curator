"""Evaluation harness for photo search: which way of wording a prompt finds the right photos?

Uses the yes/no answers given in the label studio as the answer key. For every label it
ranks only the photos a person has judged, then reports:

  P@10  of the first 10 photos shown, how many are right
  AP    average precision: 1.0 means every right photo comes before every wrong one
  AUC   chance that a right photo is ranked above a wrong one (0.5 = guessing)

    python compare_prompts.py [--weights clip.pt]
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from curator.clip_model import ClipModel, mean_vector
from curator.config import Config

# label -> (plain sentence, several detailed sentences)
WORDING = {
    "pitches": ("a photo of a founder pitching a startup", [
        "a photo of a founder pitching a startup to judges",
        "a person presenting on stage next to a slide",
        "a speaker with a microphone presenting to an audience"]),
    "award": ("a photo of people receiving an award", [
        "a photo of people receiving an award or certificate on stage",
        "a person being handed a trophy or a large cheque",
        "people on stage holding a certificate"]),
    "fireside chat": ("a photo of a fireside chat", [
        "two people talking in chairs on a stage",
        "an interview on stage with two or three seated people",
        "a seated panel discussion on stage"]),
    "lamp lighting": ("a photo of a lamp lighting ceremony", [
        "people lighting a traditional Indian brass lamp",
        "an inauguration ceremony with a lit oil lamp",
        "a person holding a candle next to a decorated lamp"]),
    "group photo on stage": ("a group photo on stage", [
        "a large group of people posing together on a stage",
        "a team standing in a row and smiling at the camera",
        "a group photo of people at an event"]),
}


def scores(rank, right):
    """rank: scores, higher is better. right: True for photos the person said yes to."""
    order = np.asarray(right)[np.argsort(-np.asarray(rank))]
    precision = np.cumsum(order) / np.arange(1, len(order) + 1)
    yes, no = np.asarray(rank)[right], np.asarray(rank)[~np.asarray(right)]
    return {"P@10": order[:10].mean(), "AP": precision[order].mean(),
            "AUC": (yes[:, None] > no).mean()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="output")
    ap.add_argument("--weights")
    args = ap.parse_args()
    out, cfg = Path(args.out), Config()
    with open(out / "results.csv", encoding="utf-8") as f:
        key = {r["file"]: r["key"] for r in csv.DictReader(f)}
    model = ClipModel(cfg.model_name, args.weights or cfg.pretrained)
    table = []
    for name, d in json.loads((out / "labels.json").read_text(encoding="utf-8")).items():
        if name.lower() not in WORDING:
            print(f"No wordings for '{name}', skipped. Add them to WORDING")
            continue
        files = [f for f in d["yes"] + d["no"] if f in key]
        right = np.array([f in set(d["yes"]) for f in files])
        vecs = np.stack([np.load(out / "cache" / f"{key[f]}.npz")["vec"] for f in files])
        plain, detailed = WORDING[name.lower()]
        ways = {"label name only": [name], "one sentence": [plain], "3 sentences": detailed}
        for way, texts in ways.items():
            s = scores(vecs @ mean_vector(model.embed_texts(texts)), right)
            table.append({"label": name, "wording": way, "yes": int(right.sum()),
                          "no": int((~right).sum()), **{k: round(float(v), 3) for k, v in s.items()}})
            print(table[-1])
    for way in ("label name only", "one sentence", "3 sentences"):
        rows = [r for r in table if r["wording"] == way]
        if rows:
            print(way, {m: round(float(np.mean([r[m] for r in rows])), 3)
                        for m in ("P@10", "AP", "AUC")})
    (out / "prompt_comparison.json").write_text(json.dumps(table, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
