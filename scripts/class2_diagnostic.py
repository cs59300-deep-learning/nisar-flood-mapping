"""Diagnostic for label class 2, suspected flooded vegetation.

Class 2 is excluded from every metric in this project (`docs/methods.md`,
section 4.4), so no IoU exists for it. This script measures the two things that
can be measured without verified flooded-vegetation labels:

1. Where each labelled class sits in backscatter, as a median and interquartile
   range in dB for HH and HV. This is model-free and says how separable the
   flagged pixels are from dry land on radiometry alone.
2. The share of each labelled class that each source model calls water. The
   class-2 row is the diagnostic quoted in `docs/project_status.md`; the water
   and dry rows are included so the class-2 share can be read against the
   model's behaviour on the classes it was trained on.

Both source checkpoints are loaded with `encoder_weights=None`, so no
pretrained weights are downloaded; the stored state dict supplies every
parameter. Predictions are argmax over the two output classes, with no
threshold tuning.

The flagged pixels were drawn partly from this same imagery, so the labels and
the measurement are not independent, and "suspected" was never verified against
any reference layer. The figures bound what the models do with the class; they
do not establish that it is flooded.

    python scripts/class2_diagnostic.py --out reports/class2_diagnostic/class2_diagnostic.json
"""
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import rasterio
import torch

from nisar_flood.datasets.transforms import preprocess_sar_db
from nisar_flood.models.builder import build_model

DRY, WATER, FLOODED_VEG = 0, 1, 2

CLASS_NAMES = {DRY: "dry", WATER: "water", FLOODED_VEG: "suspected_flooded_veg"}

CHECKPOINTS = {
    "resnet50": "runs/unet_resnet50/seed0/best.pt",
    "maxvit": "runs/unet_maxvit/seed0/best.pt",
}


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_chip(chips: Path, masks: Path, chip_id: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the two-band chip in dB (HH, HV) and its label raster."""
    with rasterio.open(chips / f"{chip_id}.tif") as src:
        x_db = src.read().astype("float32")
    with rasterio.open(masks / f"{chip_id}_label.tif") as src:
        y = src.read(1).astype("int64")
    return x_db, y


def load_model(path: Path, device: str) -> torch.nn.Module:
    """Rebuild a source model from its checkpoint's own config block."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    arch = {**ckpt["config"]["model"], "encoder_weights": None}
    model = build_model(arch).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chips", type=Path, default=Path("data/chips"))
    parser.add_argument("--masks", type=Path, default=Path("data/labels/masks"))
    parser.add_argument(
        "--out", type=Path,
        default=Path("reports/class2_diagnostic/class2_diagnostic.json"),
    )
    args = parser.parse_args()

    device = pick_device()
    suffix = "_label.tif"
    chip_ids = sorted(p.name[: -len(suffix)] for p in args.masks.glob(f"*{suffix}"))
    if not chip_ids:
        raise SystemExit(f"no label rasters found in {args.masks}")
    print(f"device: {device}; chips: {len(chip_ids)}")

    models = {
        name: load_model(Path(path), device) for name, path in CHECKPOINTS.items()
    }

    samples = {label: {"HH": [], "HV": []} for label in CLASS_NAMES}
    counts = {
        name: {
            f"{key}_{suffix2}": 0
            for key in CLASS_NAMES.values()
            for suffix2 in ("total", "as_water")
        }
        for name in models
    }

    with torch.no_grad():
        for i, chip_id in enumerate(chip_ids, 1):
            x_db, y = load_chip(args.chips, args.masks, chip_id)
            x = torch.from_numpy(preprocess_sar_db(x_db))[None].to(device)

            for name, model in models.items():
                pred = model(x).argmax(1)[0].cpu().numpy()
                for label, key in CLASS_NAMES.items():
                    selected = y == label
                    counts[name][f"{key}_total"] += int(selected.sum())
                    counts[name][f"{key}_as_water"] += int(
                        (pred[selected] == WATER).sum()
                    )

            for label in CLASS_NAMES:
                selected = y == label
                if selected.any():
                    samples[label]["HH"].append(x_db[0][selected])
                    samples[label]["HV"].append(x_db[1][selected])

            if i % 15 == 0 or i == len(chip_ids):
                print(f"  {i}/{len(chip_ids)}")

    backscatter = {}
    for label in (WATER, FLOODED_VEG, DRY):
        row = {}
        for band in ("HH", "HV"):
            values = np.concatenate(samples[label][band])
            row[band] = {
                "n": int(values.size),
                "p25": float(np.percentile(values, 25)),
                "median": float(np.median(values)),
                "p75": float(np.percentile(values, 75)),
            }
        backscatter[CLASS_NAMES[label]] = row

    share = {}
    for name, count in counts.items():
        share[name] = {
            key: (
                count[f"{key}_as_water"] / count[f"{key}_total"]
                if count[f"{key}_total"]
                else None
            )
            for key in CLASS_NAMES.values()
        }

    print("\nBackscatter by labelled class (dB, median [p25, p75])")
    for key, row in backscatter.items():
        print(
            f"{key:>22}  HH {row['HH']['median']:7.2f} "
            f"[{row['HH']['p25']:.2f}, {row['HH']['p75']:.2f}]   "
            f"HV {row['HV']['median']:7.2f} "
            f"[{row['HV']['p25']:.2f}, {row['HV']['p75']:.2f}]   "
            f"n={row['HH']['n']:,}"
        )

    print("\nShare of each labelled class the model calls water")
    for name, row in share.items():
        print(
            f"{name:>10}  flooded veg {row['suspected_flooded_veg'] * 100:5.2f}%   "
            f"water {row['water'] * 100:5.2f}%   dry {row['dry'] * 100:5.2f}%"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(UTC).isoformat(),
                "chips": len(chip_ids),
                "checkpoints": CHECKPOINTS,
                "backscatter_db": backscatter,
                "share_called_water": share,
                "pixel_counts": counts,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
