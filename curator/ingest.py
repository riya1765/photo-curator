"""Stage 1: find photos, open any format, read EXIF, detect the source."""
import os
import re
from pathlib import Path

import exifread
import numpy as np
import pillow_heif
import rawpy
from PIL import Image, ImageOps

pillow_heif.register_heif_opener()  # teaches Pillow to open .heic files

RAW_EXT = {".cr2", ".cr3", ".nef", ".arw", ".dng", ".raf", ".orf", ".rw2"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}
MAX_SIDE = 1024  # every photo is shrunk to this, so blur scores are comparable

CAMERA_MAKES = ("canon", "nikon", "sony", "fujifilm", "panasonic", "olympus",
                "om digital", "leica", "pentax", "ricoh", "sigma", "hasselblad")


def find_photos(folder):
    """Search all subfolders, including Google Drive shortcuts (links)."""
    exts, found, seen = RAW_EXT | IMG_EXT, [], set()
    for root, dirs, files in os.walk(folder, followlinks=True):
        real = os.path.realpath(root)
        if real in seen:      # a link pointing back to a folder already searched
            dirs.clear()
            continue
        seen.add(real)
        found += [Path(root) / f for f in files if Path(f).suffix.lower() in exts]
    return sorted(found)


def find_file(roots, file):
    """The photo itself, or its smaller copy made by make_web_copy.py."""
    for root in roots:
        for path in (Path(root) / file, Path(root) / f"{file}.jpg"):
            if path.exists():
                return path
    return None


def load_image(path, max_side=MAX_SIDE):
    """Return (upright RGB image, long side at most max_side; original pixel count)."""
    path = Path(path)
    if path.suffix.lower() in RAW_EXT:
        with rawpy.imread(str(path)) as raw:
            pixels = raw.postprocess(use_camera_wb=True, half_size=True)
            pixels_total = raw.sizes.width * raw.sizes.height
        img = Image.fromarray(np.asarray(pixels))
    else:
        img = ImageOps.exif_transpose(Image.open(path))  # fix sideways phone photos
        pixels_total = img.width * img.height
    img = img.convert("RGB")
    img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return img, pixels_total


def read_exif(path):
    """Return {make, model, taken}. Missing values are empty strings."""
    path = Path(path)
    info = {"make": "", "model": "", "taken": ""}
    try:
        if path.suffix.lower() in RAW_EXT:
            with open(path, "rb") as f:
                tags = exifread.process_file(f, details=False)
            info["make"] = str(tags.get("Image Make", ""))
            info["model"] = str(tags.get("Image Model", ""))
            info["taken"] = str(tags.get("EXIF DateTimeOriginal", ""))
        else:
            with Image.open(path) as img:
                exif = img.getexif()
                info["make"] = str(exif.get(271, ""))
                info["model"] = str(exif.get(272, ""))
                # DateTimeOriginal (36867) sits inside the Exif sub-block (0x8769)
                info["taken"] = str(exif.get_ifd(0x8769).get(36867, ""))
    except Exception:
        pass  # broken metadata must not stop the pipeline
    return {k: v.replace("\x00", "").strip() for k, v in info.items()}


def detect_source(path, exif):
    """One of: dslr, iphone, android, whatsapp, screenshot, unknown."""
    path = Path(path)
    name, make, model = path.name.lower(), exif["make"].lower(), exif["model"].lower()

    # WhatsApp strips EXIF, so the file name is the only clue left.
    if re.search(r"img-\d{8}-wa\d+", name) or "whatsapp" in name:
        return "whatsapp"
    if "screenshot" in name or "screen shot" in name:
        return "screenshot"
    if "apple" in make or "iphone" in model:
        return "iphone"
    # Sony makes both cameras and phones; its phones are called Xperia / XQ-...
    if make.startswith("sony") and re.search(r"xperia|^xq-|^so-", model):
        return "android"
    if make.startswith(CAMERA_MAKES):
        return "dslr"   # covers mirrorless cameras too
    if make:
        return "android"  # Samsung, Google, Xiaomi, OnePlus, vivo, ...
    if path.suffix.lower() in RAW_EXT - {".dng"}:
        return "dslr"
    return "unknown"
