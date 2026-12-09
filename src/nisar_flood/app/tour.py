"""A short guided tour that drives the app instead of talking over it.

Each step selects a page, a chip and a model, so the visitor watches the real
app change rather than reading a description of it. The selections are written
straight into the sidebar widgets' own session-state keys.
"""
from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from . import data, inference

# Keys the tour owns. The leading underscore keeps them clear of the widget
# keys in sidebar_controls, which the tour writes to but does not own.
INDEX = "_tour_step"
RUNNING = "_tour_running"
PENDING = "_tour_pending"
SEEN = "_tour_seen"

DATE = "2026-06-18"
OPEN_WATER = "N023_20260618_006800_011600"   # 0.99 of the chip is labelled water
MIXED = "N023_20260618_009600_004800"        # a narrow channel under forest


@dataclass(frozen=True)
class Step:
    page: str
    title: str
    body: str
    model: str = "threshold"    # "threshold", or a substring of a checkpoint path
    chip: str = OPEN_WATER


STEPS: list[Step] = [
    Step(
        page="Flood Map",
        model="threshold",
        chip=OPEN_WATER,
        title="This is radar, not a photograph",
        body="You are looking at NISAR, a satellite radar, over the Amazon near Manaus. Radar sees "
             "through cloud and at night, which an optical satellite cannot. Smooth water bounces the "
             "beam away from the sensor, so **water comes back dark**.\n\n"
             "The blue overlay is simply every pixel darker than a fixed cut-off — no machine learning "
             "at all. It is the benchmark everything else has to beat.",
    ),
    Step(
        page="Flood Map",
        model="maxvit",
        chip=OPEN_WATER,
        title="Now the deep-learning model",
        body="Same chip, same moment, but the map is now drawn by a U-Net with a **MaxViT** encoder. "
             "It was trained on *Sentinel-1* — a different satellite at a different radar wavelength — "
             "and it has never seen a NISAR image.\n\n"
             "The speckle the threshold scattered across the land is gone. Whether that transfer works "
             "is the question this project asks.",
    ),
    Step(
        page="Compare + Export",
        model="maxvit",
        chip=OPEN_WATER,
        title="Scored against a human",
        body="Three panels: the raw radar, the model's answer, and a label drawn by hand. Underneath, "
             "the overlap between the last two is scored.\n\n"
             "On this chip the model reaches about **0.99 water IoU**. It is an easy one, though — a "
             "wide, open river.",
    ),
    Step(
        page="Compare + Export",
        model="resnet50",
        chip=MIXED,
        title="A harder chip, and a conventional CNN",
        body="A narrow channel running under forest. The model here is a U-Net with a **ResNet50** "
             "encoder — the conventional choice for this kind of task.\n\n"
             "It loses most of the channel, scoring roughly **0.25**.",
    ),
    Step(
        page="Compare + Export",
        model="maxvit",
        chip=MIXED,
        title="Same chip, transformer encoder",
        body="Only the encoder changed. MaxViT recovers the channel at roughly **0.84**.\n\n"
             "Same training data, same preprocessing, same chip — the difference is architecture. It is "
             "the clearest result in the project.",
    ),
    Step(
        page="Transfer Results",
        model="maxvit",
        chip=MIXED,
        title="Three questions, three measured answers",
        body="**RQ1** — zero-shot, there is no transfer gap at all. Both models score *higher* on NISAR "
             "than on their own Sentinel-1 test split, largely because this scene is about 38% water "
             "against 12.5%.\n\n"
             "**RQ2** — five hand-labelled NISAR chips buy about 83% of the gain that 35 do.\n\n"
             "**RQ3** — stripped to co-polarisation only, MaxViT keeps 73% of its skill where the "
             "ResNet keeps 35%.",
    ),
    Step(
        page="Ground Truth",
        model="maxvit",
        chip=MIXED,
        title="Measured against people, not satellites",
        body="Every number above is measured against 55 chips labelled by hand, because no satellite "
             "can see under a canopy to check.\n\n"
             "Our labellers agree with each other at **0.827 water IoU**, a reminder that the answer "
             "key itself isn't perfect. The curve is the Manaus river gauge with the eight NISAR passes marked.",
    ),
    Step(
        page="About",
        model="maxvit",
        chip=MIXED,
        title="What this is not",
        body="The limitations are set out in full on this page and they matter: the NISAR products are "
             "provisional, the chips overlap so the RQ2 curve is optimistic and its intervals too "
             "narrow, and flooded forest was never scored — it is flagged in the labels but nothing "
             "independent confirms it, so every result here is about open water.\n\n"
             "This is a research demo, not a flood warning. **Have a look around.**",
    ),
]


def _predictor(want: str) -> inference.Predictor:
    """The predictor a step asks for, or the nearest one this machine has."""
    predictors = inference.available_predictors(data.find_checkpoints())
    if want == "threshold":
        return predictors[0]
    checkpoints = [p for p in predictors if p.kind == "checkpoint"]
    for p in checkpoints:
        if want in (p.path or "").lower():
            return p
    return checkpoints[0] if checkpoints else predictors[0]


def start() -> None:
    st.session_state[INDEX] = 0
    st.session_state[RUNNING] = True
    st.session_state[PENDING] = True
    st.session_state[SEEN] = True


def stop() -> None:
    st.session_state[RUNNING] = False


def running() -> bool:
    return bool(st.session_state.get(RUNNING))


def autostart() -> None:
    """Open the tour for a visitor who has not seen it in this session."""
    if not st.session_state.get(SEEN):
        start()


def apply_pending() -> None:
    """Write the current step's selections before the sidebar is drawn.

    Streamlit rejects a session-state write to a widget's key once that widget
    exists in the current run, so a step's selections are staged by the button
    that was clicked and written here, at the top of the following run.
    """
    if not st.session_state.get(PENDING):
        return
    st.session_state[PENDING] = False
    step = STEPS[st.session_state.get(INDEX, 0)]
    st.session_state["page"] = step.page
    st.session_state["date"] = DATE
    st.session_state["gold_only"] = True
    st.session_state["chip"] = step.chip
    st.session_state["predictor"] = _predictor(step.model)


def _move(to: int) -> None:
    st.session_state[INDEX] = to
    st.session_state[PENDING] = True


def sidebar_button() -> None:
    label = "Restart the tour" if st.session_state.get(SEEN) else "Take the 2-minute tour"
    if st.sidebar.button(label, use_container_width=True, disabled=running()):
        start()
        st.rerun()


def bar() -> None:
    """The tour's own panel, drawn above whichever page is showing."""
    if not running():
        return
    i = st.session_state.get(INDEX, 0)
    step = STEPS[i]
    last = i == len(STEPS) - 1

    with st.container(border=True):
        st.markdown(f"<div class='tour-tag'>Guided tour · step {i + 1} of {len(STEPS)}</div>",
                    unsafe_allow_html=True)
        st.markdown(f"#### {step.title}")
        st.markdown(step.body)
        st.progress((i + 1) / len(STEPS))

        back, nxt, _, quit_ = st.columns([1, 1, 4, 1])
        if back.button("← Back", disabled=i == 0, use_container_width=True):
            _move(i - 1)
            st.rerun()
        if nxt.button("Finish" if last else "Next →", type="primary", use_container_width=True):
            if last:
                stop()
            else:
                _move(i + 1)
            st.rerun()
        if quit_.button("Skip tour", use_container_width=True):
            stop()
            st.rerun()
