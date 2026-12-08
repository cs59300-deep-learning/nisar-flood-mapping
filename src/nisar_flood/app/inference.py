"""CPU inference for the demo: a dB-threshold baseline and any local checkpoint.

A predictor returns a water probability map (float32, NaN where the chip has
no valid data) and a boolean water mask. Nothing here needs a GPU.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..datasets.transforms import preprocess_sar_db
from ..pipeline.radiometry import DB_FLOOR

THRESHOLD_KEY = "threshold"

CHANNEL_MAPPINGS = {
    "HH→VV, HV→VH (default)": ("hh", "hv"),
    "HV→VV, HH→VH (swapped)": ("hv", "hh"),
    "HH→both (HH only)": ("hh", "hh"),
}


@dataclass(frozen=True)
class Predictor:
    key: str                     # THRESHOLD_KEY or the checkpoint path
    label: str
    kind: str                    # "threshold" or "checkpoint"
    path: str | None = None


def checkpoint_label(path: Path) -> str:
    """Name a checkpoint by its run directory, not just its seed directory.

    Checkpoints are stored as runs/<run>/<seed>/best.pt, so the seed directory
    alone is "seed0" for every arm and cannot tell them apart.
    """
    parts = [p for p in (path.parent.parent.name, path.parent.name) if p not in ("", "/")]
    return "Checkpoint · " + "/".join([*parts, path.name])


def available_predictors(checkpoints: list[Path]) -> list[Predictor]:
    out = [Predictor(THRESHOLD_KEY, "dB threshold baseline (no model)", "threshold")]
    for p in checkpoints:
        out.append(Predictor(str(p), checkpoint_label(p), "checkpoint", str(p)))
    return out


def smp_available() -> tuple[bool, str]:
    try:
        import segmentation_models_pytorch  # noqa: F401
        import torch  # noqa: F401
        return True, ""
    except Exception as exc:  # ImportError, or a broken torch install
        return False, f"{type(exc).__name__}: {exc}"


# --------------------------------------------------------------------------- threshold
def predict_threshold(chip: dict, *, threshold_db: float, band: str):
    """Water where backscatter is darker than a dB threshold.

    The 'probability' is a logistic of the distance to the threshold (2 dB scale).
    It is a margin score, not a calibrated probability.
    """
    arr = chip["hv"] if band == "hv" and chip["hv"] is not None else chip["hh"]
    score = 1.0 / (1.0 + np.exp(-(threshold_db - arr) / 2.0))
    prob = np.where(chip["valid"] & np.isfinite(arr), score, np.nan).astype("float32")
    return prob, np.nan_to_num(prob, nan=0.0) >= 0.5


# --------------------------------------------------------------------------- checkpoint
def load_model(path: str):
    """Rebuild a model from the config stored in its checkpoint (CPU, eval mode)."""
    import torch
    from ..models.builder import build_model

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(ckpt["config"]["model"])
    cfg["encoder_weights"] = None            # the checkpoint holds the weights; no ImageNet download
    model = build_model(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt.get("config", {}).get("name", Path(path).parent.name)


def predict_checkpoint(chip: dict, model, *, mapping: str, prob_threshold: float):
    """Run a Sentinel-1-trained model on a NISAR chip with the chosen channel mapping."""
    import torch

    first, second = CHANNEL_MAPPINGS[mapping]
    bands = []
    for name in (first, second):
        arr = chip[name] if chip[name] is not None else chip["hh"]
        # Invalid pixels are set to the shared dB floor so they look like the darkest
        # possible signal rather than 0 dB; they are masked out of every output anyway.
        bands.append(preprocess_sar_db(np.where(chip["valid"], arr, DB_FLOOR)))
    x = torch.from_numpy(np.stack(bands)[None])
    with torch.no_grad():
        prob = torch.softmax(model(x), dim=1)[0, 1].numpy()
    prob = np.where(chip["valid"], prob, np.nan).astype("float32")
    return prob, np.nan_to_num(prob, nan=0.0) >= prob_threshold


def summarise(mask: np.ndarray, valid: np.ndarray, pixel_km2: float) -> dict:
    n_valid = int(valid.sum())
    n_water = int((mask & valid).sum())
    return {
        "water_km2": n_water * pixel_km2,
        "valid_km2": n_valid * pixel_km2,
        "water_fraction": n_water / n_valid if n_valid else float("nan"),
    }
