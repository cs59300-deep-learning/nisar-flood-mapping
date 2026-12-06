"""Image and map rendering for the demo. Pure numpy/PIL/folium; no Streamlit calls."""
from __future__ import annotations

import numpy as np

WATER = (89, 195, 224)          # predicted water
LAND = (63, 96, 72)             # not water
NODATA = (200, 200, 200)
TP, FP, FN = (89, 195, 224), (224, 105, 58), (201, 162, 39)
VEG = (155, 127, 209)           # flagged flooded vegetation (never scored)

DB_STRETCH = (-25.0, 0.0)       # same grey stretch as data/qa/chip_qa_20_samples.png


def backscatter_rgb(band_db: np.ndarray, valid: np.ndarray) -> np.ndarray:
    lo, hi = DB_STRETCH
    g = (np.clip(np.nan_to_num(band_db, nan=lo), lo, hi) - lo) / (hi - lo)
    rgb = np.repeat((g * 255).astype("uint8")[..., None], 3, axis=2)
    rgb[~valid] = NODATA
    return rgb


def mask_rgb(mask: np.ndarray, valid: np.ndarray) -> np.ndarray:
    rgb = np.empty(mask.shape + (3,), dtype="uint8")
    rgb[:] = LAND
    rgb[mask] = WATER
    rgb[~valid] = NODATA
    return rgb


def label_rgb(label: np.ndarray, valid: np.ndarray) -> np.ndarray:
    rgb = np.empty(label.shape + (3,), dtype="uint8")
    rgb[:] = LAND
    rgb[label == 1] = WATER
    rgb[label == 2] = VEG
    rgb[(label == -1) | ~valid] = NODATA
    return rgb


def scorable(label: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Pixels that count: labelled 0/1 and valid. Class 2 and -1 are never scored."""
    return valid & ((label == 0) | (label == 1))


def error_rgb(mask: np.ndarray, label: np.ndarray, valid: np.ndarray) -> np.ndarray:
    ok = scorable(label, valid)
    truth = label == 1
    rgb = np.empty(mask.shape + (3,), dtype="uint8")
    rgb[:] = LAND
    rgb[ok & mask & truth] = TP
    rgb[ok & mask & ~truth] = FP
    rgb[ok & ~mask & truth] = FN
    rgb[~ok] = NODATA
    return rgb


def water_rgba(mask: np.ndarray, valid: np.ndarray, prob: np.ndarray | None = None) -> np.ndarray:
    """Transparent overlay: water in blue, with alpha following confidence if given."""
    rgba = np.zeros(mask.shape + (4,), dtype="uint8")
    rgba[..., :3] = WATER
    alpha = np.where(mask & valid, 255, 0)
    if prob is not None:
        alpha = np.where(mask & valid, 90 + 165 * np.clip(np.nan_to_num(prob), 0, 1), 0)
    rgba[..., 3] = alpha.astype("uint8")
    return rgba


def confidence_rgba(prob: np.ndarray) -> np.ndarray:
    """Distance from the 0.5 decision boundary: dark = unsure, bright = sure."""
    conf = np.abs(np.nan_to_num(prob, nan=0.5) - 0.5) * 2
    rgba = np.zeros(prob.shape + (4,), dtype="uint8")
    rgba[..., 0] = (255 * (1 - conf)).astype("uint8")
    rgba[..., 1] = (200 * conf + 55).astype("uint8")
    rgba[..., 2] = 80
    rgba[..., 3] = np.where(np.isnan(prob), 0, 200).astype("uint8")
    return rgba


def latlon_bounds(crs: str, bounds: tuple) -> list[list[float]]:
    from rasterio.warp import transform_bounds
    w, s, e, n = transform_bounds(crs, "EPSG:4326", *bounds)
    return [[s, w], [n, e]]


BASEMAPS = {
    "Satellite (Esri)": ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/"
                         "MapServer/tile/{z}/{y}/{x}", "Esri World Imagery"),
    "Streets (OpenStreetMap)": ("OpenStreetMap", None),
}


def build_map(chip: dict, layers: list[tuple[str, np.ndarray, float]], basemap: str,
              footprints: list[tuple[str, tuple, bool]] | None = None):
    """folium map centred on a chip with one ImageOverlay per (name, rgba, opacity)."""
    import folium

    bounds = latlon_bounds(chip["crs"], chip["bounds"])
    centre = [(bounds[0][0] + bounds[1][0]) / 2, (bounds[0][1] + bounds[1][1]) / 2]
    tiles, attr = BASEMAPS[basemap]
    m = folium.Map(location=centre, zoom_start=12, tiles=tiles, attr=attr, control_scale=True)
    for name, rgba, opacity in layers:
        folium.raster_layers.ImageOverlay(image=rgba, bounds=bounds, opacity=opacity,
                                          name=name, interpolation="nearest").add_to(m)
    folium.Rectangle(bounds, color="#f2c14e", weight=2, dash_array="8 6", fill=False,
                     tooltip=chip["chip_id"]).add_to(m)
    for cid, b, labelled in footprints or []:
        folium.Rectangle(latlon_bounds(chip["crs"], b), color="#2c8a5a" if labelled else "#8fb3c0",
                         weight=1, fill=False, tooltip=cid + (" ★" if labelled else "")).add_to(m)
    folium.LayerControl(collapsed=True).add_to(m)
    return m


def comparison_png(chip: dict, prob, mask, label, title: str) -> bytes:
    """Four-panel figure for sharing: backscatter, prediction, reference, errors."""
    import io

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    valid = chip["valid"]
    panels = [("NISAR HH backscatter (dB)", backscatter_rgb(chip["hh"], valid)),
              ("Prediction", mask_rgb(mask, valid))]
    if label is not None:
        panels += [("Reference: hand label", label_rgb(label, valid)),
                   ("Agreement", error_rgb(mask, label, valid))]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.8), squeeze=False)
    for ax, (name, img) in zip(axes[0], panels):
        ax.imshow(img)
        ax.set_title(name, fontsize=10)
        ax.axis("off")
    handles = [Patch(color=np.array(WATER) / 255, label="Water / agree"),
               Patch(color=np.array(LAND) / 255, label="Not water"),
               Patch(color=np.array(FP) / 255, label="Model only"),
               Patch(color=np.array(FN) / 255, label="Reference only"),
               Patch(color=np.array(VEG) / 255, label="Flooded veg. (not scored)"),
               Patch(color=np.array(NODATA) / 255, label="No data / ignored")]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    return buf.getvalue()
