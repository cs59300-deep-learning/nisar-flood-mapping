"""NISAR Flood Mapper: the demo app (issues #31, #32, #33).

    streamlit run src/nisar_flood/app/streamlit_app.py

Pick a date and chip, see the predicted flood map on a basemap, compare it with
the hand label, and export a GeoTIFF. Runs on CPU; no code needed from the user.
"""
import sys
from pathlib import Path

# Make `nisar_flood` importable when launched with `streamlit run` without `pip install -e .`
_SRC = str(Path(__file__).resolve().parents[2])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import streamlit as st  # noqa: E402

from nisar_flood.app import tour, views  # noqa: E402

st.set_page_config(page_title="NISAR Flood Mapper", page_icon="🌊", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
.sw{display:inline-block;width:14px;height:14px;border-radius:3px;margin-right:8px;vertical-align:-2px}
.sw.dash{border:2px dashed #f2c14e;box-sizing:border-box}
.pending{background:#fff4e0;border:1px solid #f0c98c;color:#7a4300;padding:.6rem .9rem;border-radius:8px;
         font-size:.92rem}
section[data-testid="stSidebar"] h5{margin-top:.6rem;color:#8fb3c0;font-size:.8rem;letter-spacing:.06em;
         text-transform:uppercase}
.tour-tag{color:inherit;opacity:.6;font-size:.78rem;letter-spacing:.08em;text-transform:uppercase;
         font-weight:600;margin-bottom:.2rem}
</style>
""", unsafe_allow_html=True)

# The tour writes the sidebar widgets' session-state keys, which Streamlit
# only accepts before those widgets are built.
tour.autostart()
tour.apply_pending()

PAGES = {
    "Flood Map": ("🌊", True),
    "Compare + Export": ("🧭", True),
    "Transfer Results": ("📈", False),
    "Ground Truth": ("🛰️", False),
    "About": ("ℹ️", False),
}

st.sidebar.markdown("### NISAR Flood Mapper")
st.sidebar.caption("CS 59300 · Sentinel-1 → NISAR transfer")
page = st.sidebar.radio("Navigate", list(PAGES), format_func=lambda p: f"{PAGES[p][0]}  {p}",
                        key="page", label_visibility="collapsed")
tour.sidebar_button()
st.sidebar.divider()

needs_chip = PAGES[page][1] or page == "Transfer Results"
sel = views.sidebar_controls() if needs_chip else None

tour.bar()

# Each branch is a statement, not a bare conditional expression: Streamlit's
# magic display renders the value of a bare expression, which printed the
# functions' None under every page.
if page == "Flood Map":
    if sel:
        views.flood_map(sel)
    else:
        st.info("Choose a date that has chips in the sidebar.")
elif page == "Compare + Export":
    if sel:
        views.compare_export(sel)
    else:
        st.info("Choose a date that has chips in the sidebar.")
elif page == "Transfer Results":
    views.transfer_results(sel)
elif page == "Ground Truth":
    views.ground_truth()
else:
    views.about()
