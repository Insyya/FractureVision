import time
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

MODEL_PATH = "models/best.onnx"
MAX_MB = 20
CLASS_LABELS = {                      # model class id -> name shown in the app (order taken from best.onnx)
    0: "Bone anomaly",
    1: "Bone lesion",
    2: "Fracture",
    3: "Metal",
    4: "Periosteal reaction",
    5: "Pronator sign",
    6: "Soft tissue",
    7: "Text (side marker)",
}
NAME_TO_ID = {v: k for k, v in CLASS_LABELS.items()}
FRACTURE_ID = NAME_TO_ID["Fracture"]
DISCLAIMER = ("**Research prototype only.** FractureVision is an academic decision-support prototype "
              "for research and educational use. It is not a cleared medical device and must not "
              "replace review by a radiologist.")

st.set_page_config(page_title="FractureVision", page_icon="🦴", layout="wide")

st.markdown("""
<style>
[data-testid="stMainBlockContainer"] {
    padding: 2rem 3rem 3rem 3rem;   /* top  right  bottom  left */
    max-width: 1100px;
}
.fv-subtitle { color: #6b7280; margin-top: -0.75rem; margin-bottom: 1.25rem; }
.st-key-filter_mobile { display: none !important; }      /* collapsible filter: phones only */

/* ---------- tablets ---------- */
@media (max-width: 900px) {
    [data-testid="stMainBlockContainer"] { padding: 1.5rem 1.5rem 2.5rem 1.5rem; }
}

/* ---------- phones ---------- */
@media (max-width: 640px) {
    [data-testid="stMainBlockContainer"] { padding: 2rem 0.85rem 2rem 0.85rem; }
    h1 { font-size: 1.7rem !important; }
    h3 { font-size: 1.15rem !important; }
    .fv-subtitle { font-size: 0.9rem; margin-top: -0.5rem; }

    /* findings filter: hide the open desktop chips, show the collapsible one */
    .st-key-filter_desktop { display: none !important; }
    .st-key-filter_mobile { display: block !important; }

    /* metrics as a 2 x 2 grid instead of 4 stacked rows */
    .st-key-metrics [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; gap: 0.5rem !important; }
    .st-key-metrics [data-testid="stColumn"] {
        flex: 1 1 calc(50% - 0.5rem) !important;
        min-width: calc(50% - 0.5rem) !important;
        width: calc(50% - 0.5rem) !important;
    }
    [data-testid="stMetricValue"] { font-size: 1.4rem !important; }
    [data-testid="stMetricLabel"] p { font-size: 0.8rem !important; }

    /* full-width, finger-friendly download button */
    [data-testid="stDownloadButton"] button { width: 100%; min-height: 3rem; }
}
</style>
""", unsafe_allow_html=True)

st.title("🦴 FractureVision")
st.markdown('<p class="fv-subtitle">AI-assisted bone fracture detection and localization '
            'in pediatric wrist X-rays using YOLOv8n </p>', unsafe_allow_html=True)


@st.cache_resource
def load_model():
    m = YOLO(MODEL_PATH, task="detect")
    m.predict(np.zeros((640, 640, 3), np.uint8), imgsz=640, verbose=False)   # warm-up
    return m


model = load_model()

# ---------------- 1. findings filter (chips wrap onto several lines on phones) ----------------
# Two copies of the chips share one selection: an always-open one for desktop and a
# collapsible one (closed by default) for phones. CSS shows only the right one per screen size.
ALL = "All findings"
options = [ALL] + list(CLASS_LABELS.values())
ss = st.session_state
if "findings" not in ss:
    ss.findings = ss.f_desk = ss.f_mob = ["Fracture"]


def sync_findings(src, other):
    new = list(ss[src] or [])
    if ALL in new and ALL not in ss.findings:      # "All" just picked -> clear the others
        new = [ALL]
    elif ALL in new and len(new) > 1:              # a single finding picked while "All" was on -> drop "All"
        new = [x for x in new if x != ALL]
    ss.findings = new
    ss[src] = ss[other] = new


def findings_chips(key, other):
    kw = dict(key=key, on_change=sync_findings, args=(key, other), label_visibility="collapsed")
    if hasattr(st, "pills"):      # Streamlit 1.40+ : clickable chips
        st.pills("Findings to show", options, selection_mode="multi", **kw)
    else:                         # older Streamlit: fallback
        st.multiselect("Findings to show", options, **kw)


with st.container(key="filter_desktop"):
    st.markdown("**Findings to show**")
    findings_chips("f_desk", "f_mob")

with st.container(key="filter_mobile"):
    st.markdown("**Findings to show**")
    chosen = list(CLASS_LABELS.values()) if ALL in ss.findings else ss.findings
    if not chosen:
        summary = "No finding selected"
    elif ALL in ss.findings:
        summary = "All findings are selected"
    else:
        summary = f"{', '.join(chosen)} {'is' if len(chosen) == 1 else 'are'} selected"
    with st.expander(summary, expanded=False):
        findings_chips("f_mob", "f_desk")

picked = list(ss.findings)
selected = list(CLASS_LABELS.values()) if ALL in picked else picked   # "All findings" = every class

# ---------------- 2. settings ----------------
st.subheader("Detection settings")
conf = st.slider("Confidence threshold", 0.10, 0.95, 0.25, 0.05,
                 help="Only boxes with confidence at or above this value are shown. "
                      "Lower = fewer missed findings, more false alarms.")

# ---------------- 3. upload ----------------
st.subheader("Upload X-ray")
upload = st.file_uploader("PNG, JPG or JPEG · max 20 MB", type=["png", "jpg", "jpeg"])


def footer():
    st.divider()
    st.warning(DISCLAIMER)


if upload is None:
    st.info("Upload a wrist X-ray to begin.")
    footer()
    st.stop()
if not selected:
    st.error("Select at least one finding to show.")
    footer()
    st.stop()
if upload.size > MAX_MB * 1024 * 1024:
    st.error("The file is larger than 20 MB.")
    footer()
    st.stop()

image = cv2.imdecode(np.frombuffer(upload.getvalue(), np.uint8), cv2.IMREAD_COLOR)   # kept in memory only
if image is None:
    st.error("This file could not be read as an image.")
    footer()
    st.stop()

# ---------------- detection ----------------
t0 = time.perf_counter()
class_ids = [NAME_TO_ID[name] for name in selected]
result = model.predict(image, imgsz=640, conf=conf, iou=0.3, classes=class_ids, verbose=False)[0]
result.names = {i: n for i, n in CLASS_LABELS.items()}   # readable labels drawn on the boxes
annotated = result.plot()
total_ms = (time.perf_counter() - t0) * 1000

rows = [{"Finding": CLASS_LABELS[int(b.cls)],
         "Confidence": f"{float(b.conf):.0%}",
         "Box (x1, y1, x2, y2)": ", ".join(str(int(v)) for v in b.xyxy[0].tolist())} for b in result.boxes]
n_frac = sum(int(b.cls) == FRACTURE_ID for b in result.boxes)
top_conf = max((float(b.conf) for b in result.boxes), default=0.0)

# ---------------- results ----------------
st.divider()
st.subheader("Results")
with st.container(key="metrics"):           # 4 across on desktop, 2 x 2 on phones
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Fractures found", n_frac if "Fracture" in selected else "–")
    m2.metric("Findings shown", len(rows))
    m3.metric("Top confidence", f"{top_conf:.0%}" if rows else "–")
    m4.metric("Processing time", f"{total_ms:.0f} ms")

if "Fracture" in selected:
    if n_frac:
        st.success(f"{n_frac} possible fracture(s) found. Please confirm with a radiologist.")
    else:
        st.info("No fracture detected above the confidence threshold.")

# side by side on desktop; Streamlit stacks them (input, then result) on phones
c1, c2 = st.columns(2, gap="large")
with c1:
    st.markdown("**Input radiograph**")
    st.image(image, channels="BGR", width="stretch")
with c2:
    st.markdown("**Detection result**")
    st.image(annotated, channels="BGR", width="stretch")

st.markdown("**Detections**")
if rows:
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
else:
    st.write("No findings above the threshold for the selected classes.")

s = result.speed
st.caption(f"Preprocess {s['preprocess']:.0f} ms · Inference {s['inference']:.0f} ms · "
           f"Postprocess {s['postprocess']:.0f} ms · Total {total_ms:.0f} ms")

ok, png = cv2.imencode(".png", annotated)
st.download_button("⬇ Download annotated image", png.tobytes(), "fracturevision_result.png", "image/png",
                   width="stretch")

footer()
