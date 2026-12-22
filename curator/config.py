"""Every number you may want to tune lives here."""
from dataclasses import dataclass


@dataclass
class Config:
    # Model
    model_name: str = "ViT-B-32"
    pretrained: str = "laion2b_s34b_b79k"
    batch_size: int = 32

    # Junk rules
    junk_threshold: float = 0.50    # above this, a photo is not about people: junk or venue
    blur_threshold: float = 0.17    # sharpness below this is "blurry"

    # Final quality score = weighted sum (weights add to 1)
    w_content: float = 0.5          # how much it looks like a good event moment
    w_aesthetic: float = 0.3        # how much it looks like a well-taken photo
    w_sharpness: float = 0.2

    # Selection
    dedupe_threshold: float = 0.96  # cosine similarity at or above this = same shot
    mmr_lambda: float = 0.7         # 1.0 = only quality, 0.0 = only variety
    top_k: int = 6
