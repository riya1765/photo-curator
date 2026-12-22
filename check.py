"""A short blind check of the two decisions the pipeline makes.

1. python check.py make photos   -> writes output/check.html
2. Open it, answer Y or N, save check.csv into this folder
3. python check.py score         -> prints the results

Part 1: every flagged photo mixed with 34 kept ones. "Is it unusable?"
Part 2: 40 duplicate pairs mixed with 20 look-alike pairs that were NOT called
        duplicates. "Same shot?"
The page never shows what the pipeline decided.
"""
import base64
import io
import json
import random
import sys
from pathlib import Path

import numpy as np

from curator.ingest import load_image
from evaluate import read

PAGE = """<!doctype html><meta charset=utf-8><title>Check</title>
<meta name=viewport content="width=device-width">
<style>body{font:20px system-ui;text-align:center;margin:12px;color:#222;background:#fff}
#pics{display:flex;gap:8px;justify-content:center;height:66vh}
#pics img{min-width:0;max-width:100%;height:100%;object-fit:contain}
button{font:inherit;padding:14px 26px;margin:8px;cursor:pointer}</style>
<div id=count></div><h3 id=ask></h3><div id=pics></div>
<button onclick="mark(1)">Yes (Y)</button><button onclick="mark(0)">No (N)</button>
<button onclick="back()">Undo (U)</button><button onclick="save()">Download check.csv</button>
<script>
const items = __ITEMS__, answers = [];
const questions = {
  junk: "Is this photo UNUSABLE? Yes only if it is too blurry, or shows neither people nor the venue.",
  pair: "Are these two the SAME shot, so that keeping one is enough?"};
function show() {
  const n = answers.length, done = n === items.length;
  count.textContent = done ? "All done. Download check.csv." : `${n + 1} of ${items.length}`;
  ask.textContent = done ? "" : questions[items[n].kind];
  pics.innerHTML = "";
  if (!done) for (const src of items[n].imgs) {
    const i = new Image(); i.src = src; i.alt = "Photo to check"; pics.append(i);
  }
}
function mark(x) { if (answers.length < items.length) { answers.push(x); show(); } }
function back() { answers.pop(); show(); }
function save() {
  const text = "id,answer\\n" + answers.map((a, i) => items[i].id + "," + a).join("\\n") + "\\n";
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], {type: "text/csv"}));
  a.download = "check.csv"; a.click();
}
onkeydown = e => ({y: () => mark(1), n: () => mark(0), u: back}[e.key.toLowerCase()] || (() => {}))();
show();
</script>"""


def picture(path):
    img, _ = load_image(path)
    img.thumbnail((900, 900))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def look_alikes(rows, out, n):
    """The most similar pairs that were still kept as separate photos."""
    kept = [r for r in rows if r["status"] in ("good", "picked", "venue")]
    vecs = np.stack([np.load(out / "cache" / f"{r['key']}.npz")["vec"] for r in kept])
    sims = np.triu(vecs @ vecs.T, k=1)
    pairs, used = [], set()
    for flat in np.argsort(-sims, axis=None):
        i, j = divmod(int(flat), len(kept))
        if i in used or j in used:
            continue
        used |= {i, j}
        pairs.append((kept[i], kept[j]))
        if len(pairs) == n:
            break
    return pairs


def make(folder, out):
    folder, out, rng = Path(folder), Path(out), random.Random(0)
    rows = read(out / "results.csv")
    by_name = {}
    for r in rows:
        by_name.setdefault(Path(r["file"]).name, []).append(r)

    flagged = [r for r in rows if r["status"] in ("junk", "blurry")]
    kept = [r for r in rows if r["status"] in ("good", "picked", "venue")]
    singles = [("junk", 1, (r,)) for r in flagged]
    singles += [("junk", 0, (r,)) for r in rng.sample(kept, min(34, len(kept)))]

    # File names can repeat across folders; skip a pair when the owner is unclear
    twins = [(r, by_name[r["duplicate_of"]][0]) for r in rows
             if r["status"] == "duplicate" and len(by_name[r["duplicate_of"]]) == 1]
    pairs = [("pair", 1, p) for p in rng.sample(twins, min(40, len(twins)))]
    pairs += [("pair", 0, p) for p in look_alikes(rows, out, 20)]
    rng.shuffle(singles)
    rng.shuffle(pairs)

    items, key = [], []
    for n, (kind, said, photos) in enumerate(singles + pairs):
        items.append({"id": n, "kind": kind, "imgs": [picture(folder / p["file"]) for p in photos]})
        key.append({"kind": kind, "said": said, "files": [p["file"] for p in photos]})
    (out / "check_key.json").write_text(json.dumps(key), encoding="utf-8")
    page = out / "check.html"
    page.write_text(PAGE.replace("__ITEMS__", json.dumps(items)), encoding="utf-8")
    print(f"Open {page} ({len(items)} questions)")


def score(answers, key):
    result = {}
    for kind, name in (("junk", "unusable"), ("pair", "same_shot")):
        rows = [(key[int(a["id"])]["said"], int(a["answer"])) for a in answers
                if key[int(a["id"])]["kind"] == kind]
        said_yes = [a for s, a in rows if s == 1]
        said_no = [a for s, a in rows if s == 0]
        result[name] = {
            "pipeline_said_yes": f"{sum(said_yes)} of {len(said_yes)} correct",
            "pipeline_said_no": f"{len(said_no) - sum(said_no)} of {len(said_no)} correct"}
    return result


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "make" and len(sys.argv) == 3:
        make(sys.argv[2], "output")
    elif mode == "score":
        key = json.loads(Path("output/check_key.json").read_text(encoding="utf-8"))
        print(json.dumps(score(read("check.csv"), key), indent=2))
    else:
        print(__doc__)
