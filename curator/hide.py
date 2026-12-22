"""Blur faces before a photo is shown, for demos and screenshots (BLUR_FACES=1)."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

DETECTOR = Path("models/face_detection_yunet_2023mar.onnx")


def more_faces(pixels):
    """Look again with a low limit. A wrong blur is fine here, a missed face is not."""
    if not DETECTOR.exists():
        return []
    k = 1600 / max(pixels.shape[:2])
    small = cv2.cvtColor(cv2.resize(pixels, None, fx=k, fy=k), cv2.COLOR_RGB2BGR)
    finder = cv2.FaceDetectorYN.create(str(DETECTOR), "", (small.shape[1], small.shape[0]), 0.3)
    found = finder.detect(small)[1]
    return [] if found is None else [f[:4] / k for f in found]


def inside(face, box):
    x, y = face[0] + face[2] / 2, face[1] + face[3] / 2
    return box[0] < x < box[0] + box[2] and box[1] < y < box[1] + box[3]


def blur_faces(img, boxes, keep=()):
    """boxes and keep are (x, y, width, height). Faces in keep stay sharp."""
    pixels = np.asarray(img)
    h, w = pixels.shape[:2]
    boxes = list(boxes) + [f for f in more_faces(pixels) if not any(inside(f, k) for k in keep)]
    if not boxes:
        return img
    size = max(float(b[3]) for b in boxes)
    step = max(1, int(size / 5))
    soft = cv2.resize(pixels, (max(1, w // step), max(1, h // step)), interpolation=cv2.INTER_AREA)
    soft = cv2.resize(soft, (w, h), interpolation=cv2.INTER_LINEAR)
    mask = np.zeros((h, w), np.uint8)
    for x, y, bw, bh in boxes:
        cv2.ellipse(mask, (int(x + bw / 2), int(y + bh / 2)),
                    (max(1, int(bw * 0.78)), max(1, int(bh * 0.78))), 0, 0, 360, 255, -1)
    return Image.fromarray(np.where(mask[..., None] > 0, soft, pixels))


def blur_tile(img):
    """A face tile is all face, so blur the whole picture."""
    return img.resize((7, 7), Image.Resampling.BOX).resize(img.size, Image.Resampling.BICUBIC)
