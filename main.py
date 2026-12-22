"""Usage: python main.py photos --out output --top 6"""
import argparse
import json

from curator.clip_model import ClipModel
from curator.config import Config
from curator.pipeline import run

if __name__ == "__main__":
    cfg = Config()
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("--out", default="output")
    p.add_argument("--top", type=int, default=cfg.top_k)
    p.add_argument("--blur", type=float, default=cfg.blur_threshold)
    p.add_argument("--junk", type=float, default=cfg.junk_threshold)
    p.add_argument("--dedupe", type=float, default=cfg.dedupe_threshold)
    p.add_argument("--weights", default=cfg.pretrained,
                   help="weights name, or path to a downloaded weights file")
    a = p.parse_args()
    cfg.top_k, cfg.blur_threshold = a.top, a.blur
    cfg.junk_threshold, cfg.dedupe_threshold = a.junk, a.dedupe
    cfg.pretrained = a.weights
    print("Loading CLIP (the first run downloads the weights)...")
    model = ClipModel(cfg.model_name, cfg.pretrained)
    print(json.dumps(run(a.folder, a.out, cfg, model), indent=2, ensure_ascii=False))
    print(f"Open {a.out}/gallery.html to see the result")
