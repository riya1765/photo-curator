"""How often is the junk filter right?

1. python evaluate.py sample   -> writes output/label.html with 150 random photos
2. Open it, press K (keep) or J (junk), then save labels.csv into this folder
3. python evaluate.py score    -> prints precision and recall
"""
import base64
import csv
import json
import random
import sys
from pathlib import Path

PAGE = """<!doctype html><meta charset=utf-8><title>Label photos</title>
<meta name=viewport content="width=device-width">
<style>body{font:18px system-ui;text-align:center;margin:16px;color:#222;background:#fff}
img{max-width:100%;height:55vh;object-fit:contain}
button{font:inherit;padding:14px 22px;margin:8px;cursor:pointer}</style>
<p id=count></p><img id=photo alt="Photo to label"><br>
<button onclick="mark(0)">Keep (K)</button><button onclick="mark(1)">Junk (J)</button>
<button onclick="back()">Undo (U)</button><button onclick="save()">Download labels.csv</button>
<script>
const items = __ITEMS__, answers = [];
function show() {
  const n = answers.length, done = n === items.length;
  count.textContent = done ? "All done. Download labels.csv." : `Photo ${n + 1} of ${items.length}`;
  photo.hidden = done;
  if (!done) photo.src = items[n].img;
}
function mark(x) { if (answers.length < items.length) { answers.push(x); show(); } }
function back() { answers.pop(); show(); }
function save() {
  const q = s => '"' + s.replaceAll('"', '""') + '"';
  const text = "file,is_junk\\n" + answers.map((a, i) => q(items[i].file) + "," + a).join("\\n") + "\\n";
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], {type: "text/csv"}));
  a.download = "labels.csv"; a.click();
}
onkeydown = e => ({k: () => mark(0), j: () => mark(1), u: back}[e.key.toLowerCase()] || (() => {}))();
show();
</script>"""


def read(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def make_label_page(out, n):
    """The page hides the model's own answer, so it cannot influence you."""
    out = Path(out)
    rows = read(out / "results.csv")
    items = []
    for r in random.Random(0).sample(rows, min(n, len(rows))):
        data = base64.b64encode((out / "thumbs" / f"{r['key']}.jpg").read_bytes()).decode()
        items.append({"file": r["file"], "img": "data:image/jpeg;base64," + data})
    page = out / "label.html"
    page.write_text(PAGE.replace("__ITEMS__", json.dumps(items).replace("<", "\\u003c")),
                    encoding="utf-8")
    return page


def score(labels, results):
    said = {r["file"]: r["status"] in ("junk", "blurry") for r in results}
    pairs = [(said[r["file"]], r["is_junk"].strip() == "1") for r in labels
             if r["is_junk"].strip() in ("0", "1") and r["file"] in said]
    tp = sum(s and t for s, t in pairs)
    fp = sum(s and not t for s, t in pairs)
    fn = sum(t and not s for s, t in pairs)
    return {"labelled": len(pairs),
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "good_photos_wrongly_flagged": fp, "junk_missed": fn}


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "sample":
        print("Open", make_label_page("output", 150))
    elif mode == "score":
        print(json.dumps(score(read("labels.csv"), read("output/results.csv")), indent=2))
    else:
        print(__doc__)
