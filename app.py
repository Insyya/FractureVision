import time
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

MODEL_PATH = "models/best.onnx"
MAX_MB = 20
CLASS_LABELS = {                      # model class id -> name shown in the app
    0: "Fracture",
    1: "Bone lesion",
    2: "Bone anomaly",
    3: "Metal",
    4: "Periosteal reaction",
    5: "Pronator sign",
    6: "Soft tissue",
    7: "Text (side marker)",
}
NAME_TO_ID = {v: k for k, v in CLASS_LABELS.items()}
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
</style>
""", unsafe_allow_html=True)

st.title("FractureVision-AI-assisted bone fracture detection and localization in pediatric wrist X-rays")


@st.cache_resource
def load_model():
    m = YOLO(MODEL_PATH, task="detect")
    m.predict(np.zeros((640, 640, 3), np.uint8), imgsz=640, verbose=False)   # warm-up
    return m


model = load_model()

# ---------------- 1. findings filter (chips in one line) ----------------
st.markdown("**Findings to show**")
ALL = "All findings"
options = [ALL] + list(CLASS_LABELS.values())
if hasattr(st, "pills"):          # Streamlit 1.40+ : clickable chips
    picked = st.pills("Findings to show", options, selection_mode="multi",
                      default=["Fracture"], label_visibility="collapsed")
else:                             # older Streamlit: fallback
    picked = st.multiselect("Findings to show", options, default=["Fracture"],
                            label_visibility="collapsed")
picked = list(picked or [])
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
annotated = result.plot()
total_ms = (time.perf_counter() - t0) * 1000

rows = [{"Finding": CLASS_LABELS[int(b.cls)],
         "Confidence": f"{float(b.conf):.0%}",
         "Box (x1, y1, x2, y2)": [int(v) for v in b.xyxy[0].tolist()]} for b in result.boxes]
n_frac = sum(int(b.cls) == 2 for b in result.boxes)
top_conf = max((float(b.conf) for b in result.boxes), default=0.0)

# ---------------- results ----------------
st.divider()
st.subheader("Results")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Fractures found", n_frac if "Fracture" in selected else "–")
m2.metric("All findings shown", len(rows))
m3.metric("Highest confidence", f"{top_conf:.0%}" if rows else "–")
m4.metric("Processing time", f"{total_ms:.0f} ms")

if "Fracture" in selected:
    if n_frac:
        st.success(f"{n_frac} possible fracture(s) found. Please confirm with a radiologist.")
    else:
        st.info("No fracture detected above the confidence threshold.")

c1, c2 = st.columns(2, gap="large")
with c1:
    st.markdown("**Input radiograph**")
    st.image(image, channels="BGR")
with c2:
    st.markdown("**Detection result**")
    st.image(annotated, channels="BGR")

st.markdown("**Detections**")
if rows:
    st.dataframe(pd.DataFrame(rows), hide_index=True)
else:
    st.write("No findings above the threshold for the selected classes.")

s = result.speed
st.caption(f"Preprocess {s['preprocess']:.0f} ms · Inference {s['inference']:.0f} ms · "
           f"Postprocess {s['postprocess']:.0f} ms · Total {total_ms:.0f} ms")

ok, png = cv2.imencode(".png", annotated)
st.download_button("⬇ Download annotated image", png.tobytes(), "fracturevision_result.png", "image/png")

footer()
