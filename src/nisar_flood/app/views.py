"""The five pages of the demo. Each function draws one page."""
from __future__ import annotations

from dataclasses import dataclass, field

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from ..metrics.iou import HEADLINE_METRIC, IoUMeter
from . import data, export, inference, viz

PIXEL_NOTE = "20 m pixels · 512 × 512 chip ≈ 10 × 10 km"


# =========================================================================== shared
@dataclass
class Selection:
    chip_id: str
    date: str
    polarisations: str
    predictor: inference.Predictor
    params: dict = field(default_factory=dict)

    def settings_text(self) -> str:
        p = self.params
        if self.predictor.kind == "threshold":
            return f"{p['band'].upper()} < {p['threshold_db']:.1f} dB"
        return f"mapping {p['mapping']}, water probability ≥ {p['prob_threshold']:.2f}"


@st.cache_data(show_spinner=False)
def get_chips_table() -> pd.DataFrame:
    return data.chips_table()


@st.cache_data(show_spinner=False)
def get_granules() -> pd.DataFrame:
    return data.granules_table()


@st.cache_data(show_spinner=False)
def get_chip(chip_id: str) -> dict:
    return data.read_chip(chip_id)


@st.cache_data(show_spinner=False)
def get_label(chip_id: str):
    return data.read_label(chip_id)


@st.cache_resource(show_spinner="Loading model on CPU…")
def get_model(path: str):
    return inference.load_model(path)


@st.cache_data(show_spinner="Running flood mapping…")
def run_prediction(chip_id: str, kind: str, path: str | None, threshold_db: float, band: str,
                   mapping: str, prob_threshold: float):
    chip = get_chip(chip_id)
    if kind == "threshold":
        return inference.predict_threshold(chip, threshold_db=threshold_db, band=band)
    model, _ = get_model(path)
    return inference.predict_checkpoint(chip, model, mapping=mapping, prob_threshold=prob_threshold)


def predict(sel: Selection):
    p = sel.params
    return run_prediction(sel.chip_id, sel.predictor.kind, sel.predictor.path, p["threshold_db"],
                          p["band"], p["mapping"], p["prob_threshold"])


def _go(page: str):
    st.session_state["page"] = page


def card(label: str, value: str, help_: str | None = None):
    st.metric(label, value, help=help_, border=True)


def pending(msg: str):
    st.markdown(f"<div class='pending'>⏳ {msg}</div>", unsafe_allow_html=True)


# =========================================================================== sidebar
def sidebar_controls() -> Selection | None:
    chips, granules = get_chips_table(), get_granules()

    st.sidebar.markdown("##### Observation")
    labels = {r.date: f"{r.date} · {r.polarisations} · {r.water_regime}" +
                      ("" if r.n_chips else "  (no chips yet)") for r in granules.itertuples()}
    date = st.sidebar.selectbox("Observation date", list(labels), format_func=labels.get,
                                key="date", index=0,
                                help="All 8 NISAR granules are listed. Only dates with chips can be mapped.")
    on_date = chips[chips["date"].astype(str) == date]
    if on_date.empty:
        st.sidebar.warning("This granule has not been cut into chips yet.")
        return None

    only_gold = st.sidebar.checkbox("Only hand-labelled chips ★", value=True, key="gold_only")
    pool = on_date[on_date["labelled"]] if only_gold and on_date["labelled"].any() else on_date
    chip_id = st.sidebar.selectbox(
        f"Chip ({len(pool)} available)", pool["chip_id"].tolist(), key="chip",
        format_func=lambda c: c + (" ★" if c in set(on_date[on_date["labelled"]]["chip_id"]) else ""))

    st.sidebar.markdown("##### Model")
    predictors = inference.available_predictors(data.find_checkpoints())
    predictor = st.sidebar.selectbox("Model", predictors, key="predictor",
                                     format_func=lambda p: p.label)
    params = {"threshold_db": -15.0, "band": "hh", "mapping": next(iter(inference.CHANNEL_MAPPINGS)),
              "prob_threshold": 0.5}
    if predictor.kind == "threshold":
        params["band"] = st.sidebar.radio("Band", ["hh", "hv"], horizontal=True, key="band",
                                          format_func=str.upper)
        params["threshold_db"] = st.sidebar.slider("Water if darker than (dB)", -30.0, -5.0, -15.0, 0.5,
                                                   key="thr_db")
    else:
        ok, why = inference.smp_available()
        if not ok:
            st.sidebar.error("Install `segmentation-models-pytorch` and `timm` to run checkpoints.\n\n" + why)
        params["mapping"] = st.sidebar.selectbox("HH/HV → model channels", list(inference.CHANNEL_MAPPINGS),
                                                 key="mapping",
                                                 help="The source model saw VV/VH; NISAR gives HH/HV. This is "
                                                      "open decision 0.2 in docs/methods.md and part of RQ3.")
        params["prob_threshold"] = st.sidebar.slider("Water probability threshold", 0.05, 0.95, 0.5, 0.05,
                                                     key="p_thr")
    if len(predictors) == 1:
        st.sidebar.caption("No checkpoint found. Put `best.pt` under `runs/` or set `NISAR_FLOOD_CKPT` "
                           "to use the trained model.")
    st.sidebar.caption(PIXEL_NOTE)
    pol = granules.loc[granules["date"] == date, "polarisations"].iloc[0]
    return Selection(chip_id, date, pol, predictor, params)


# =========================================================================== page 1
def flood_map(sel: Selection):
    chip = get_chip(sel.chip_id)
    prob, mask = predict(sel)
    valid = chip["valid"]
    stats = inference.summarise(mask, valid, data.pixel_area_km2(chip))

    st.title("Predicted flood map")
    st.caption("Central Amazon floodplain · Solimões–Negro confluence · NISAR L-band GCOV")
    if sel.predictor.kind == "threshold":
        st.info("**Baseline view.** This is a plain dB threshold, not the deep-learning model. Use it as the "
                "benchmark the models have to beat.", icon="ℹ️")
    else:
        st.warning("**Zero-shot.** The model was trained on Sentinel-1 (C-band) and has never seen NISAR. "
                   "Flooded forest under the canopy may be missed.", icon="⚠️")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        card("Flooded area", f"{stats['water_km2']:.1f} km²", "Predicted water pixels × 20 m × 20 m")
    with c2:
        card("Water share of chip", f"{stats['water_fraction']:.1%}")
    with c3:
        conf_label = "Mean confidence" if sel.predictor.kind == "checkpoint" else "Mean margin score"
        wet = mask & valid
        card(conf_label, f"{np.nanmean(prob[wet]):.2f}" if wet.any() else "–",
             "Mean water probability over predicted-water pixels. For the dB baseline this is a distance-to-"
             "threshold score, not a calibrated probability.")
    with c4:
        card("Observed", pd.Timestamp(sel.date).strftime("%d %b %Y"), f"NISAR GCOV · {sel.polarisations}")

    tab_map, tab_img = st.tabs(["🗺️ Interactive map", "🖼️ Image view (offline)"])
    with tab_map:
        left, right = st.columns([3, 1])
        with right:
            basemap = st.selectbox("Basemap", list(viz.BASEMAPS), key="basemap")
            opacity = st.slider("Overlay opacity", 0.1, 1.0, 0.7, 0.05, key="opacity")
            show_conf = st.checkbox("Confidence layer", value=False, key="show_conf")
            show_hh = st.checkbox("HH backscatter layer", value=False, key="show_hh")
            show_fp = st.checkbox("All chip footprints", value=False, key="show_fp",
                                  help="Green = hand-labelled ★, grey = not labelled")
            st.markdown(
                "**Legend**\n\n"
                "<span class='sw' style='background:#59c3e0'></span> Predicted water  \n"
                "<span class='sw' style='background:#d0d0d0'></span> Masked (no data)  \n"
                "<span class='sw dash'></span> Chip footprint", unsafe_allow_html=True)
            st.caption("Basemap tiles need internet. The overlay is placed by the chip's lat/lon bounding box.")
        with left:
            from streamlit_folium import st_folium
            layers = []
            if show_hh:
                rgba = np.dstack([viz.backscatter_rgb(chip["hh"], valid),
                                  np.where(valid, 255, 0).astype("uint8")])
                layers.append(("HH backscatter", rgba, 0.9))
            if show_conf:
                layers.append(("Confidence", viz.confidence_rgba(prob), 0.8))
            layers.append(("Predicted water", viz.water_rgba(mask, valid), opacity))
            footprints = None
            if show_fp:
                t = get_chips_table()
                t = t[t["date"].astype(str) == sel.date]
                footprints = [(r.chip_id, tuple(float(v) for v in r.bbox.split(",")), bool(r.labelled))
                              for r in t.itertuples()]
            m = viz.build_map(chip, layers, basemap, footprints)
            st_folium(m, height=520, use_container_width=True, returned_objects=[], key="map")
    with tab_img:
        a, b = st.columns(2)
        a.image(viz.backscatter_rgb(chip["hh"], valid), caption="NISAR HH backscatter (dB, −25 to 0)",
                width="stretch")
        blend = (0.35 * viz.backscatter_rgb(chip["hh"], valid) + 0.65 * viz.mask_rgb(mask, valid)).astype("uint8")
        b.image(blend, caption="Predicted water over backscatter", width="stretch")

    st.button("Compare with the reference and export →", on_click=_go, args=("Compare + Export",))


# =========================================================================== page 2
def compare_export(sel: Selection):
    chip = get_chip(sel.chip_id)
    prob, mask = predict(sel)
    valid = chip["valid"]
    label = get_label(sel.chip_id)
    stats = inference.summarise(mask, valid, data.pixel_area_km2(chip))

    st.title("Compare and export")
    st.caption(f"Chip `{sel.chip_id}` · {sel.date} · {sel.predictor.label}")

    cols = st.columns(3 if label is not None else 2)
    cols[0].image(viz.backscatter_rgb(chip["hh"], valid), caption="NISAR HH backscatter (dB)",
                  width="stretch")
    cols[1].image(viz.mask_rgb(mask, valid), caption="Model prediction", width="stretch")
    iou = None
    if label is not None:
        cols[2].image(viz.label_rgb(label, valid), caption="Reference: hand label (gold)",
                      width="stretch")
        ok = viz.scorable(label, valid)
        meter = IoUMeter()
        meter.update(mask.astype("int64"), np.where(ok, (label == 1).astype("int64"), 255))
        m = meter.compute()
        iou = m["iou_water"]

        st.subheader("Agreement with the hand label")
        a, b, c, d = st.columns(4)
        with a: card("Water IoU", "–" if np.isnan(iou) else f"{iou:.3f}")
        with b: card("Precision", "–" if np.isnan(m["precision"]) else f"{m['precision']:.3f}")
        with c: card("Recall", "–" if np.isnan(m["recall"]) else f"{m['recall']:.3f}")
        with d: card("F1", "–" if np.isnan(m["f1"]) else f"{m['f1']:.3f}")
        left, right = st.columns([2, 1])
        left.image(viz.error_rgb(mask, label, valid), caption="Agreement map", width="stretch")
        with right:
            st.markdown(
                "<span class='sw' style='background:#59c3e0'></span> Agree (water)  \n"
                "<span class='sw' style='background:#e0693a'></span> Model only (false positive)  \n"
                "<span class='sw' style='background:#c9a227'></span> Reference only (missed)  \n"
                "<span class='sw' style='background:#d0d0d0'></span> Ignored", unsafe_allow_html=True)
            st.caption("Pixels flagged *suspected flooded vegetation* (class 2), unusable (−1) or invalid are "
                       "excluded, as in `docs/labelling_protocol.md`. Annotators agree with each other at "
                       "0.827 IoU, which is the ceiling for any score here.")
    else:
        st.info("No hand label for this chip, so there is no reference to compare against. "
                "Tick **Only hand-labelled chips ★** in the sidebar to pick one that has one.")

    st.subheader("Export and share")
    title = f"{sel.chip_id} · {sel.date} · {sel.predictor.label}"
    summary = export.summary_text(
        chip_id=sel.chip_id, date=sel.date, model=sel.predictor.label, settings=sel.settings_text(),
        polarisations=sel.polarisations, water_km2=stats["water_km2"], valid_km2=stats["valid_km2"],
        water_fraction=stats["water_fraction"], iou=None if iou is None or np.isnan(iou) else iou,
        reference="hand label (gold)" if label is not None else None)
    x1, x2, x3, x4 = st.columns(4)
    x1.download_button("⬇ Prediction GeoTIFF", export.mask_geotiff(chip, mask), f"{sel.chip_id}_water.tif",
                       "image/tiff", width="stretch",
                       help=f"uint8: 1 water, 0 not water, 255 no data · {chip['crs']}")
    x2.download_button("⬇ Probability GeoTIFF", export.probability_geotiff(chip, prob),
                       f"{sel.chip_id}_prob.tif", "image/tiff", width="stretch")
    x3.download_button("⬇ Comparison PNG", viz.comparison_png(chip, prob, mask, label, title),
                       f"{sel.chip_id}_comparison.png", "image/png", width="stretch")
    x4.download_button("⬇ Summary (.txt)", summary, f"{sel.chip_id}_summary.txt", "text/plain",
                       width="stretch")
    with st.expander("Preview summary"):
        st.code(summary, language="text")
    st.caption(f"GeoTIFFs keep the chip's CRS ({chip['crs']}), 20 m grid and extent, so they open "
               "directly in QGIS or ArcGIS.")


# =========================================================================== page 3
@st.cache_data(show_spinner="Scoring every hand-labelled chip on this machine…")
def score_gold(kind: str, path: str | None, threshold_db: float, band: str, mapping: str,
               prob_threshold: float):
    chips = get_chips_table()
    rows, meter = [], IoUMeter()
    for cid in chips.loc[chips["labelled"], "chip_id"]:
        label = get_label(cid)
        if label is None:
            continue
        chip = get_chip(cid)
        _, mask = run_prediction(cid, kind, path, threshold_db, band, mapping, prob_threshold)
        ok = viz.scorable(label, chip["valid"])
        target = np.where(ok, (label == 1).astype("int64"), 255)
        one = IoUMeter()
        one.update(mask.astype("int64"), target)
        meter.update(mask.astype("int64"), target)
        r = one.compute()
        rows.append({"chip": cid, "iou": r["iou_water"], "label_water": float((target == 1).sum() / max(ok.sum(), 1)),
                     "pred_water": float((mask & ok).sum() / max(ok.sum(), 1))})
    return pd.DataFrame(rows), meter.compute()


def transfer_results(sel: Selection | None):
    st.title("Does a Sentinel-1 flood model transfer to NISAR?")
    st.caption("Three research questions, three measured numbers. Panels fill in as results files appear in "
               "`reports/`.")

    # ---- the Sentinel-1 baseline (real, committed)
    st.subheader("Source domain: Sentinel-1 baseline (Sen1Floods11)")
    rows = []
    for f in sorted(data.REPORTS.glob("*/eval.json")):
        ev = data.read_json(f)
        if not ev:
            continue
        for split, r in ev["results"].items():
            rows.append({"run": f.parent.name, "split": split, "per-chip IoU": r[HEADLINE_METRIC],
                         "pooled IoU": r["iou_water"], "precision": r["precision"], "recall": r["recall"],
                         "chips scored": r["n_chips_scored"]})
    if rows:
        df = pd.DataFrame(rows)
        a, b = st.columns([1, 2])
        top = df[df["split"] == "test"]
        with a:
            if not top.empty:
                card("Sentinel-1 test IoU", f"{top.iloc[0]['per-chip IoU']:.3f}",
                     "Per-chip mean water IoU, the Sen1Floods11 definition. Published FCN: 0.3125.")
            card("Published (Bonafilia 2020)", "0.3125")
        b.dataframe(df, hide_index=True, width="stretch")
    else:
        pending("No `reports/*/eval.json` found.")

    # ---- RQ1..RQ3 result files
    zs = data.read_json(data.REPORTS / "transfer" / "zero_shot.json")
    ft = data.read_json(data.REPORTS / "transfer" / "finetune_curve.json")
    pol = data.read_json(data.REPORTS / "transfer" / "polarisation_ablation.json")

    st.subheader("RQ1 · Zero-shot gap on NISAR")
    if zs:
        z = pd.DataFrame(zs["runs"])
        st.dataframe(z, hide_index=True, width="stretch")
        long = z.melt("model", var_name="regime", value_name="IoU")
        st.altair_chart(alt.Chart(long).mark_bar().encode(
            x=alt.X("regime:N", title=None), y=alt.Y("IoU:Q", scale=alt.Scale(domain=[0, 1])),
            color="model:N", xOffset="model:N").properties(height=260), width="stretch")
    else:
        pending("Zero-shot NISAR IoU is pending (issue #22). Expected file: `reports/transfer/zero_shot.json`.")
        st.caption("Hypothesis H1: open water transfers; flooded forest breaks, because L-band reaches water "
                   "under trees (double bounce) and C-band does not.")

    st.subheader("RQ2 · How many labelled NISAR chips close the gap?")
    if ft:
        pts = pd.concat([pd.DataFrame(r["points"]).assign(model=r["model"]) for r in ft["runs"]])
        pts["lo"], pts["hi"] = pts["mean"] - pts["std"], pts["mean"] + pts["std"]
        base = alt.Chart(pts).encode(x=alt.X("n:Q", title="labelled NISAR chips"), color="model:N")
        st.altair_chart(base.mark_line(point=True).encode(y=alt.Y("mean:Q", title="water IoU")) +
                        base.mark_errorbar().encode(y="lo:Q", y2="hi:Q"), width="stretch")
    else:
        pending("Fine-tuning curve is pending (issue #24). Expected file: `reports/transfer/finetune_curve.json`.")
        st.caption(f"The gold set that fine-tuning draws from has {int(get_chips_table()['labelled'].sum())} "
                   "labelled chips on this machine.")

    st.subheader("RQ3 · Wavelength or polarisation?")
    if pol:
        a, b, c = st.columns(3)
        with a: card("Sentinel-1 IoU", f"{pol['baseline_iou']:.3f}")
        with b: card("Channel-permuted IoU", f"{pol['permuted_iou']:.3f}")
        with c: card("Gap from polarisation", f"{pol['share_of_gap']:.0%}")
    else:
        pending("Band-swap ablation is pending (issue #23). Expected file: `reports/transfer/polarisation_ablation.json`.")

    # ---- live scoring on gold chips (real, computed here)
    st.subheader("Live: score the selected model on the hand-labelled NISAR chips")
    if sel is None:
        st.info("Pick a date that has chips in the sidebar to enable live scoring.")
        return
    p = sel.params
    if st.button(f"Score “{sel.predictor.label}” on all gold chips", type="primary"):
        st.session_state["gold_scores"] = (sel.predictor.label, sel.settings_text(),
                                           score_gold(sel.predictor.kind, sel.predictor.path,
                                                      p["threshold_db"], p["band"], p["mapping"],
                                                      p["prob_threshold"]))
    if "gold_scores" in st.session_state:
        name, settings, (df, m) = st.session_state["gold_scores"]
        st.caption(f"{name} · {settings} · {len(df)} of {len(data.gold_ids())} gold chips have their "
                   "chip GeoTIFF on this machine, so only those are scored. Not comparable with the "
                   "55-chip numbers below.")
        a, b, c, d = st.columns(4)
        with a: card("Per-chip mean IoU", f"{m[HEADLINE_METRIC]:.3f}")
        with b: card("Pooled IoU", f"{m['iou_water']:.3f}")
        with c: card("Precision / recall", f"{m['precision']:.2f} / {m['recall']:.2f}")
        with d: card("Chips scored", f"{m['n_chips_scored']} of {len(df)}")
        s0 = data.read_json(data.EVIDENCE / "stage0_vs_gold.json")
        if s0:
            st.caption(f"For reference on the full 55-chip gold set: HAND + gauge stage0 rule "
                       f"{s0['headline']['iou_water_per_chip_mean']:.3f} "
                       f"(best possible height {s0['best_height_in_sweep']['iou_water_per_chip_mean']:.3f}). "
                       "Annotator agreement ceiling: 0.827.")
        if not df.empty:
            st.altair_chart(alt.Chart(df.sort_values("iou")).mark_bar().encode(
                x=alt.X("chip:N", sort=None, axis=alt.Axis(labelAngle=-60, title=None)),
                y=alt.Y("iou:Q", title="water IoU", scale=alt.Scale(domain=[0, 1])),
                tooltip=["chip", "iou", "label_water", "pred_water"]).properties(height=280),
                width="stretch")
            with st.expander("Per-chip table"):
                st.dataframe(df, hide_index=True, width="stretch")
    st.caption("This scores open and flooded water together. A split by regime (open water vs flooded forest) "
               "needs regime labels, which the gold set deliberately does not assign: flooded vegetation is "
               "flagged and never scored.")


# =========================================================================== page 4
def ground_truth():
    st.title("Where the answer key comes from")
    st.caption("Optical satellites cannot see under the canopy, so labels come from hand drawing, hydrology "
               "and published wetland maps. Sentinel-1 flood maps are a comparison baseline only.")
    chips, granules = get_chips_table(), get_granules()
    agree = data.read_json(data.EVIDENCE / "calibration_agreement_report.json")
    s0 = data.read_json(data.EVIDENCE / "stage0_vs_gold.json")

    a, b, c, d = st.columns(4)
    with a: card("Chips on this machine", str(len(chips)))
    with b: card("Hand-labelled (gold)", str(len(data.gold_ids())), "Annotation files in data/labels/annotations")
    with c: card("Annotator agreement", f"{agree['headline']['mean_pairwise_water_iou']:.3f}" if agree else "–",
                 "Mean pairwise water IoU, 4 labellers × 5 chips")
    with d: card("Stage0 rule vs gold", f"{s0['headline']['iou_water_per_chip_mean']:.3f}" if s0 else "–",
                 "HAND + gauge terrain rule scored on the gold set")

    st.subheader("Manaus river stage and the NISAR acquisitions")
    g = data.gauge_table()
    line = alt.Chart(g).mark_line(color="#1b6f8f").encode(
        x=alt.X("date:T", title=None), y=alt.Y("stage_m:Q", title="Stage (m)", scale=alt.Scale(zero=False)))
    gran = granules.assign(date_ts=pd.to_datetime(granules["date"]))
    if "stage_m" not in gran:
        gran["stage_m"] = np.nan
    pts = alt.Chart(gran).mark_point(size=110, filled=True, color="#e0693a").encode(
        x="date_ts:T", y="stage_m:Q",
        tooltip=["date", "polarisations", "water_regime", alt.Tooltip("stage_m:Q", format=".2f"),
                 alt.Tooltip("wet_fraction:Q", format=".1%", title="HAND wet fraction")])
    st.altair_chart((line + pts).properties(height=300), width="stretch")
    st.caption("Orange = NISAR granules. Hover for polarisation and the HAND-predicted wet fraction. "
               "Only 18 Jun has been cut into chips so far.")
    cols = [c for c in ["date", "polarisations", "water_regime", "n_chips", "stage_m", "water_height_m",
                        "wet_fraction", "status"] if c in granules]
    st.dataframe(granules[cols], hide_index=True, width="stretch")

    st.subheader("Label sources")
    c1, c2, c3 = st.columns(3)
    with c1.container(border=True):
        st.markdown("**GOLD · Hand labels**")
        st.write("Drawn in QGIS by four labellers. Flooded vegetation is flagged (class 2) and never scored. "
                 "Agreement falls as open water gets scarce: 0.97 on the wettest calibration chip, 0.70 on the driest.")
    with c2.container(border=True):
        st.markdown("**MODELLED · HAND + gauge (stage0)**")
        if s0:
            st.write(f"Wet where HAND ≤ stage − 20.51 m. Scores {s0['headline']['iou_water_per_chip_mean']:.3f} "
                     f"against the gold set: recall {s0['pooled']['recall']:.2f}, precision "
                     f"{s0['pooled']['precision']:.2f}. It floods about twice too much. An estimate, not an observation.")
    with c3.container(border=True):
        st.markdown("**PUBLISHED · JERS-1 + JRC water**")
        st.write("1995–96 wetland masks at ~90 m plus JRC seasonality. On the NISAR grid: land 74.6%, permanent "
                 "water 6.4%, flood water 19.0%. A cross-check only.")

    if agree:
        st.subheader("Inter-annotator agreement")
        pairs = pd.DataFrame({"pair": list(agree["per_pair_mean"]), "water IoU": list(agree["per_pair_mean"].values())})
        st.altair_chart(alt.Chart(pairs).mark_bar(color="#1b6f8f").encode(
            y=alt.Y("pair:N", sort="-x", title=None),
            x=alt.X("water IoU:Q", scale=alt.Scale(domain=[0.5, 1]))).properties(height=220),
            width="stretch")

    st.subheader("Evidence figures")
    figs = {"Stage0 calibration": "stage0_calibration_curve.png",
            "Inundation by date": "hand_inundation_by_date.png",
            "HAND vs NISAR": "hand_nisar_comparison.png",
            "JERS-1 + JRC layers": "reference_layers_overview.png"}
    tabs = st.tabs(list(figs))
    for tab, (name, fn) in zip(tabs, figs.items()):
        with tab:
            if (data.EVIDENCE / fn).exists():
                st.image(str(data.EVIDENCE / fn), width="stretch")
            else:
                pending(f"{fn} not found in docs/evidence.")


# =========================================================================== page 5
def about():
    st.title("About this project")
    st.markdown("""
**NISAR Flood Mapping: Sentinel-1 → NISAR deep-learning transfer** · CS 59300 Application of Deep Learning ·
Instructor Dr. Zesheng Chen · Varun Teja Chundru, Nidhi Musale, Yashada Ajit Tembe, Pushan Verma.

> Can a flood model trained on Sentinel-1 transfer to NISAR, and how much adaptation is needed?
""")
    a, b = st.columns(2)
    with a.container(border=True):
        st.markdown("#### Why we expect a gap")
        st.write("Sentinel-1 is **C-band** (~5.6 cm): it bounces off the canopy, so flooded forest looks like dry "
                 "forest. NISAR is **L-band** (~24 cm): it reaches the water under the trees and double-bounces "
                 "off trunks, so flooded forest looks *bright*. Open water is dark in both. A rule that finds "
                 "dark pixels finds rivers and misses flooded forest.")
    with b.container(border=True):
        st.markdown("#### The three questions")
        st.write("**RQ1** How big is the zero-shot gap, for open water and flooded forest?  \n"
                 "**RQ2** How many labelled NISAR chips recover it (0 / 10 / 25 / all)?  \n"
                 "**RQ3** How much of the gap is wavelength, and how much polarisation (VV/VH vs HH/HV)?")
    st.markdown("#### How to read the maps")
    st.markdown("""
- **Data:** NISAR L2 GCOV, path 68 / frame 90, 8 granules from 18 Jun to 22 Sep 2026, cut into 512 × 512 px
  (≈ 10 × 10 km) chips. Band 1 = HH, band 2 = HV, in dB.
- **Models:** the *dB threshold baseline* works with no weights. A trained checkpoint (U-Net ResNet50 / MaxViT on
  Sen1Floods11) is used if one is found on this machine. It runs on CPU.
- **Reference:** hand labels (gold). Everything else is labelled *modelled* or *published* where it appears.
""")
    st.markdown("#### Limitations, stated up front")
    st.markdown("""
- NISAR granules are **PROVISIONAL** products; values may change on reprocessing.
- Hand labels under the canopy are noisy; annotators agree at 0.827 IoU, which caps any score.
- Sen1Floods11 is σ⁰ and NISAR GCOV is γ⁰, and the source model saw VV/VH while NISAR gives HH/HV. All three
  add to the gap, which is why RQ3 is an experiment and not a footnote.
- The map overlay is placed by the chip's lat/lon bounding box, so it can be a few pixels off at the corners.
- This is a research demo, **not an operational flood warning**.
""")
    st.markdown("#### Run it yourself")
    st.code("pip install -r requirements.txt\nstreamlit run src/nisar_flood/app/streamlit_app.py", language="bash")
