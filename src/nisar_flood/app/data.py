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


# --------------------------------------------------------------------- results
# The RQ result files each have their own layout and live in their own
# directory, so each reader below returns a plain frame the views can draw
# without knowing where the numbers came from. Returning None means the file is
# absent on this machine, which the page reports as pending.
ZERO_SHOT_DIR = REPORTS / "zero_shot"
RQ2_DIRS = {"resnet50": REPORTS / "rq2_finetune_resnet50",
            "maxvit": REPORTS / "rq2_finetune_maxvit"}
POLARISATION_FINDING = ROOT / "docs" / "findings" / "rq3_polarisation_ablation.md"

METHOD_LABELS = {
    "resnet50": "U-Net + ResNet50",
    "maxvit": "U-Net + MaxViT",
    "otsu_HH": "Otsu threshold on HH (no model)",
    "oracle_threshold_HH": "dB threshold tuned on these labels",
}


def zero_shot_results() -> dict | None:
    """RQ1 (#22). Paired means over the chips every method scored, with intervals.

    The headline table in zero_shot_results.json averages each method over the
    chips it could score (53 to 55), so those means are over different chip
    sets. paired_comparison.json restricts to the common chips, which is what a
    comparison between methods needs.
    """
    paired = read_json(ZERO_SHOT_DIR / "paired_comparison.json")
    headline = read_json(ZERO_SHOT_DIR / "zero_shot_results.json")
    if not paired or not headline:
        return None
    rows = []
    for key, entry in paired.get("per_method", {}).items():
        low, high = entry.get("paired_ci", [None, None])
        rows.append({
            "method": METHOD_LABELS.get(key, key),
            "IoU": entry.get("paired_mean"),
            "low": low,
            "high": high,
            "learned": key in ("resnet50", "maxvit"),
        })
    table = pd.DataFrame(rows).sort_values("IoU").reset_index(drop=True)
    return {
        "table": table,
        "n_common": paired.get("n_chips_common"),
        "n_total": paired.get("n_chips_total"),
        "differences": paired.get("paired_differences", {}),
        "source_iou": {
            arm: info.get("val_per_chip_iou")
            for arm, info in headline.get("checkpoints", {}).items()
        },
    }


def rq2_curves() -> pd.DataFrame | None:
    """RQ2 (#24). One row per arm and subset size, with the spread across seeds."""
    rows = []
    for arm, directory in RQ2_DIRS.items():
        curve = read_json(directory / "curve.json")
        if not curve:
            continue
        for size, point in curve.get("summary", {}).items():
            rows.append({
                "model": METHOD_LABELS.get(arm, arm),
                "n": int(size),
                "mean": point.get("mean"),
                "std": point.get("std", 0.0),
                "n_seeds": point.get("n_seeds"),
            })
    if not rows:
        return None
    frame = pd.DataFrame(rows)
    frame["lo"] = frame["mean"] - frame["std"]
    frame["hi"] = frame["mean"] + frame["std"]
    return frame.sort_values(["model", "n"]).reset_index(drop=True)


def polarisation_results() -> dict | None:
    """RQ3 (#23). Retrained-seed means for the CNN arm, from summary.json.

    summary.json covers the three retrained ResNet50 seeds. The published
    seed0 checkpoints of both arms are compared in the findings document,
    which the page links rather than parses.
    """
    summary = read_json(REPORTS / "polarisation_ablation" / "summary.json")
    if not summary:
        return None
    test = summary.get("summary", {}).get("test", {})
    iou = test.get("iou", {})
    if not iou:
        return None
    order = ["identity", "swap", "co_only", "cross_only"]
    labels = {"identity": "identity (VV, VH)", "swap": "swap (VH, VV)",
              "co_only": "co-pol only (VV, VV)", "cross_only": "cross-pol only (VH, VH)"}
    rows = [{"arrangement": labels[k], "IoU": iou[k]["mean"],
             "drop vs identity": test.get("drop", {}).get(k, {}).get("mean")}
            for k in order if k in iou]
    return {
        "table": pd.DataFrame(rows),
        "n_checkpoints": test.get("n_checkpoints"),
        "has_finding_doc": POLARISATION_FINDING.exists(),
    }


def class2_diagnostic() -> dict | None:
    """What the models do with the label class that is never scored."""
    return read_json(REPORTS / "class2_diagnostic" / "class2_diagnostic.json")


def label_water_fractions() -> dict[str, float]:
    """Water share of each labelled chip, over the pixels that can be scored.

    Pixels flagged suspected flooded vegetation (2) or unusable (-1) are left
    out of both the numerator and the denominator, matching how the metrics
    treat them.
    """
    fractions: dict[str, float] = {}
    for mask in sorted(LABEL_MASKS.glob("*_label.tif")):
        chip_id = mask.name[: -len("_label.tif")]
        try:
            with rasterio.open(mask) as src:
                y = src.read(1)
        except OSError:
            continue
        scorable = int(((y == 0) | (y == 1)).sum())
        if scorable:
            fractions[chip_id] = float((y == 1).sum()) / scorable
    return fractions
