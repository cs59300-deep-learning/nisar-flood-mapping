"""Exports for practitioners: GeoTIFFs for QGIS/ArcGIS and a shareable summary (issue #33)."""
from __future__ import annotations

import numpy as np
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import Affine


def _profile(chip: dict, dtype: str, nodata) -> dict:
    return {"driver": "GTiff", "height": chip["height"], "width": chip["width"], "count": 1,
            "dtype": dtype, "crs": chip["crs"], "transform": Affine(*chip["transform"]),
            "nodata": nodata, "compress": "deflate"}


def mask_geotiff(chip: dict, mask: np.ndarray) -> bytes:
    """uint8 raster: 1 water, 0 not water, 255 no data. Same CRS, grid and extent as the chip."""
    arr = np.where(chip["valid"], mask.astype("uint8"), 255).astype("uint8")
    with MemoryFile() as mem:
        with mem.open(**_profile(chip, "uint8", 255)) as dst:
            dst.write(arr, 1)
            dst.update_tags(1, classes="0=not water,1=water,255=no data")
        return mem.read()


def probability_geotiff(chip: dict, prob: np.ndarray) -> bytes:
    """float32 water probability (or margin score for the dB baseline); NaN = no data."""
    with MemoryFile() as mem:
        with mem.open(**_profile(chip, "float32", float("nan"))) as dst:
            dst.write(prob.astype("float32"), 1)
        return mem.read()


def summary_text(*, chip_id: str, date: str, model: str, settings: str, polarisations: str,
                 water_km2: float, valid_km2: float, water_fraction: float,
                 iou: float | None, reference: str | None) -> str:
    lines = [
        "NISAR FLOOD MAP SUMMARY",
        "=======================",
        f"Chip:            {chip_id}",
        f"Observed:        {date} (NISAR L2 GCOV, {polarisations})",
        f"Model:           {model}",
        f"Settings:        {settings}",
        f"Flooded area:    {water_km2:.2f} km2 of {valid_km2:.2f} km2 valid "
        f"({water_fraction:.1%})",
    ]
    if iou is not None and reference:
        lines.append(f"Water IoU:       {iou:.3f} against {reference}")
    lines += ["",
              "Caveats: PROVISIONAL NISAR product; model trained on Sentinel-1 (C-band) and applied",
              "zero-shot unless stated; open water only, flooded forest not evaluated. Not an",
              "operational flood warning."]
    return "\n".join(lines) + "\n"
