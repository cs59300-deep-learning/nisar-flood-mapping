"""Issue #25: per-chip error analysis from committed results.

Run from the repo root: python scripts/error_by_regime.py reports/figures
"""
import json, sys, pathlib
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
def show(p): return json.loads(pathlib.Path(p).read_text())

man = pd.read_csv("data/labels/masks/labels_manifest.csv").set_index("chip_id")
frac = man.water_px / (man.water_px + man.non_water_px)
pc = pd.read_csv("reports/zero_shot/per_chip.csv").pivot(index="chip", columns="method", values="iou_water")
M = ["resnet50", "maxvit", "otsu_HH", "oracle_threshold_HH"]
pc.columns = [c if not c.startswith("thr") else "oracle_threshold_HH" for c in pc.columns]
pc = pc[M]
common = pc.dropna()
bins = pd.cut(frac.loc[common.index], [-1, .10, .30, .60, 1.01], labels=["<10%", "10-30%", "30-60%", ">=60%"])
tab = common.groupby(bins, observed=False).mean(); tab.insert(0, "chips", bins.value_counts(sort=False))
print("== zero-shot IoU by labelled water fraction (paired chips)\n", tab.round(3).to_string())
print("\n== chips below 0.3\n", (common < .3).sum().to_string())
bad = common[(common[["resnet50", "maxvit"]] < .3).all(axis=1)]
print("\n== both models < 0.3\n", bad.assign(water_frac=frac.loc[bad.index], water_px=man.water_px.loc[bad.index], excl_px=man.excluded_px.loc[bad.index]).round(3).to_string())

rng = np.random.default_rng(0)
def boot(d):
    m = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)
test = show("data/labels/rq2_splits.json")["test"]
runs = {}
for a in ["resnet50", "maxvit"]:
    for n, seeds in [(0, [0]), (5, [0, 1, 2]), (10, [0, 1, 2]), (20, [0, 1, 2]), (35, [0, 1, 2])]:
        s = [pd.Series({r["chip"]: r["iou_water"] for r in show(f"reports/rq2_finetune_{a}/run_n{n}_seed{k}.json")["per_chip"]}, dtype=float) for k in seeds]
        runs[a, n] = pd.concat(s, axis=1).mean(axis=1).loc[test]
print("\n== MaxViT - ResNet50, paired over the 20 test chips (seed-averaged), 95% bootstrap")
for n in [0, 5, 10, 20, 35]:
    d = (runs["maxvit", n] - runs["resnet50", n]).dropna().to_numpy()
    print(n, len(d), "%.4f [%.4f, %.4f]" % boot(d), "wins", (d > 0).sum())
print("\n== gain n0->n35")
for a in ["resnet50", "maxvit"]:
    d = (runs[a, 35] - runs[a, 0]).dropna()
    print(a, "%.4f [%.4f, %.4f]" % boot(d.to_numpy())); print(d.sort_values().iloc[[0, 1, -2, -1]].round(3).to_string())
t = pd.DataFrame({f"{a}_n{n}": runs[a, n] for a in ["resnet50", "maxvit"] for n in [0, 35]})
tb = pd.cut(frac.loc[t.index], [-1, .10, .30, .60, 1.01], labels=bins.cat.categories)
print("\n== test chips by water fraction\n", t.groupby(tb, observed=False).mean().round(3).to_string(), "\n", tb.value_counts(sort=False).to_string())
print("\n== n35 chips below 0.5\n", t[(t.resnet50_n35 < .5) | (t.maxvit_n35 < .5)].assign(wf=frac).round(3).to_string())
ex = t.drop("N023_20260618_005600_014000")
print("\n== means without 005600_014000\n", ex.mean().round(4).to_string())

fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
for x, m, name in zip(ax, M[:3], ["U-Net + ResNet50", "U-Net + MaxViT", "Otsu on HH"]):
    x.scatter(frac.loc[pc.index] * 100, pc[m], s=22, color="#2a6fbb")
    x.set_title(name); x.set_xlabel("labelled water in chip (%)"); x.grid(alpha=.3)
ax[0].set_ylabel("water IoU (zero-shot)")
fig.tight_layout(); fig.savefig(out / "iou_vs_water_fraction.png", dpi=180)
fig, x = plt.subplots(figsize=(6.5, 4))
for a, name, c, mk in [("resnet50", "U-Net + ResNet50", "#2a6fbb", "o"), ("maxvit", "U-Net + MaxViT", "#d9772b", "s")]:
    x.plot([0, 5, 10, 20, 35], [runs[a, n].mean() for n in [0, 5, 10, 20, 35]], marker=mk, color=c, label=name)
x.axhline(.7195, ls="--", color="gray", label="tuned -12 dB threshold (oracle)")
x.set_xlabel("NISAR chips used for fine-tuning"); x.set_ylabel("water IoU, 20 test chips"); x.grid(alpha=.3); x.legend()
fig.tight_layout(); fig.savefig(out / "transfer_comparison.png", dpi=180)
