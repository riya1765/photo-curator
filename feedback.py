"""Counts real-use mistakes from the answers people clicked while searching.

    python feedback.py [output]

"Not this person" on a photo in the sure list = a wrong photo.
"Yes, add" on a photo in the maybe list = a photo the search missed.
Only searches where somebody clicked at least once are counted as checked.
"""
import sys

from store import open_store


def report(events):
    searches, answers = {}, {}
    for d in events:
        if d["did"] == "search":
            searches[d["visit"]] = d
        else:                           # the first list and the last answer count
            key = (d["visit"], d["photo"])
            answers[key] = (answers.get(key, (d["was"],))[0], d["answer"])
    rows = {v: {"how": s["how"], "city": s["city"], "sure": s["sure"], "wrong": 0, "missed": 0}
            for v, s in searches.items()}
    for (v, _), (was, answer) in answers.items():
        if v in rows:
            rows[v]["wrong"] += was == "sure" and answer == "no"
            rows[v]["missed"] += was == "maybe" and answer == "yes"
    checked = [r for v, r in rows.items() if v in {k[0] for k in answers}]
    shown, wrong = sum(r["sure"] for r in checked), sum(r["wrong"] for r in checked)
    missed = sum(r["missed"] for r in checked)
    right = shown - wrong
    return {"searches": len(rows), "checked": len(checked), "right": right, "wrong": wrong,
            "missed": missed,
            "precision": round(right / shown, 3) if shown else None,
            "recall": round(right / (right + missed), 3) if right + missed else None}, checked


if __name__ == "__main__":
    saved = open_store(sys.argv[1] if len(sys.argv) > 1 else "output").events()
    if not saved:
        raise SystemExit("No searches saved yet. Start guest.py and search for someone first")
    total, each = report(saved)
    for r in each:
        print(r)
    print(total)
