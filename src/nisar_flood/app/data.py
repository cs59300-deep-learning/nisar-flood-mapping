"""Read-only access to the repo's chips, labels, gauge series and evidence files.

Everything here returns plain numpy / pandas objects so the Streamlit layer can
cache it. Nothing is written into the repo.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

# src/nisar_flood/app/data.py -> repo root is three levels above the package dir
ROOT = Path(os.environ.get("NISAR_FLOOD_ROOT", Path(__file__).resolve().parents[3]))
DATA = ROOT / "data"
CHIPS = DATA / "chips"
LABEL_MASKS = DATA / "labels" / "masks"
ANNOTATIONS = DATA / "labels" / "annotations"
EVIDENCE = ROOT / "docs" / "evidence"
REPORTS = ROOT / "reports"

GAUGE_CM_TO_M = 0.01      # ANA "Nivel" is in centimetres (docs/stage_calibration.md)


# --------------------------------------------------------------------------- tables
def gold_ids() -> set[str]:
    """Chips that have a hand-drawn gold annotation file."""
    return {p.stem for p in ANNOTATIONS.glob("*.geojson")}


def chips_table() -> pd.DataFrame:
    """One row per chip GeoTIFF that exists on this machine."""
    manifest = pd.read_csv(CHIPS / "manifest.csv")
    manifest["file"] = manifest["chip_id"].map(lambda c: CHIPS / f"{c}.tif")
    manifest = manifest[manifest["file"].map(Path.exists)].copy()
    gold = gold_ids()
    manifest["labelled"] = manifest["chip_id"].isin(gold)
    return manifest.sort_values(["labelled", "chip_id"], ascending=[False, True]).reset_index(drop=True)


def granules_table() -> pd.DataFrame:
    """The 8 NISAR granules, with chip counts, gauge stage and HAND wet fraction."""
    g = pd.read_csv(DATA / "granule_manifest.csv")
    g = g[g["granule_id"].str.startswith("NISAR_")].copy()
    g["date"] = g["acquisition_date"].astype(str)
    counts = chips_table().groupby("date").size()
    g["n_chips"] = g["date"].map(counts).fillna(0).astype(int)
    hand = EVIDENCE / "hand_inundation_by_date.csv"
    if hand.exists():
        h = pd.read_csv(hand)
        h["date"] = h["acquisition_date"].astype(str)
        g = g.merge(h[["date", "stage_m", "water_height_m", "wet_fraction", "status"]],
                    on="date", how="left")
    return g.sort_values("date").reset_index(drop=True)


def gauge_table() -> pd.DataFrame:
    g = pd.read_csv(DATA / "gauge" / "manaus_daily_stage_2026.csv")
    g["date"] = pd.to_datetime(g["datetime"])
    g["stage_m"] = g["mean_stage"] * GAUGE_CM_TO_M
    return g[["date", "stage_m"]]


def read_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


# --------------------------------------------------------------------------- rasters
def read_chip(chip_id: str) -> dict:
    """Both bands in dB, a validity mask and the georeferencing needed for export."""
    path = CHIPS / f"{chip_id}.tif"
    with rasterio.open(path) as src:
        bands = src.read(masked=True)
        valid = src.dataset_mask() > 0
        hh = bands[0].filled(np.nan).astype("float32")
        hv = bands[1].filled(np.nan).astype("float32") if src.count > 1 else None
        valid &= np.isfinite(hh)
        return {
            "chip_id": chip_id, "hh": hh, "hv": hv, "valid": valid,
            "crs": src.crs.to_string(), "transform": tuple(src.transform)[:6],
            "bounds": tuple(src.bounds), "height": src.height, "width": src.width,
        }


def pixel_area_km2(chip: dict) -> float:
    a, _, _, _, e, _ = chip["transform"]
    return abs(a * e) / 1e6


def read_label(chip_id: str) -> np.ndarray | None:
    """Gold label raster (1 water, 0 dry, 2 flooded vegetation, -1 unusable) or None.

    Uses the tracked-out mask when present, otherwise burns the tracked GeoJSON
    annotation with the project's own rasteriser into a temp file.
    """
    mask = LABEL_MASKS / f"{chip_id}_label.tif"
    if mask.exists():
        with rasterio.open(mask) as src:
            return src.read(1)
    annotation = ANNOTATIONS / f"{chip_id}.geojson"
    chip = CHIPS / f"{chip_id}.tif"
    if not (annotation.exists() and chip.exists()):
        return None
    from ..labelling.chip_export import rasterise_labels
    with tempfile.TemporaryDirectory() as tmp:
        out, _ = rasterise_labels(chip, annotation, Path(tmp) / "label.tif")
        with rasterio.open(out) as src:
            return src.read(1)


def find_checkpoints() -> list[Path]:
    """Model weights this machine has: $NISAR_FLOOD_CKPT, runs/**/best.pt, models/*.pt."""
    found: list[Path] = []
    env = os.environ.get("NISAR_FLOOD_CKPT")
    if env and Path(env).exists():
        found.append(Path(env))
    for pattern in ("runs/**/best.pt", "models/**/*.pt", "checkpoints/**/*.pt"):
        found += sorted(ROOT.glob(pattern))
    seen, unique = set(), []
    for p in found:
        if p.resolve() not in seen:
            seen.add(p.resolve())
            unique.append(p)
    return unique
