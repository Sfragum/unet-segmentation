
from pathlib import Path
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="U-Net Segmentation", layout="wide")
st.title("U-Net Binary Semantic Segmentation")
ROOT = Path(__file__).parent

@st.cache_resource
def load(tag):
    return str(ROOT / f"{tag}.tflite")

def predict(tag, img):
    it = tf.lite.Interpreter(model_path=load(tag))
    it.allocate_tensors()
    x = np.array(img.resize((128, 128), Image.BILINEAR), np.float32)[None] / 255
    it.set_tensor(it.get_input_details()[0]["index"], x)
    it.invoke()
    return it.get_tensor(it.get_output_details()[0]["index"])[0, ..., 0]

tag = st.sidebar.selectbox("Model", ["pedestrian", "liver"])
thr = st.sidebar.slider("Threshold", 0.1, 0.9, 0.5, 0.05)
up = st.sidebar.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
samples = sorted(p for p in (ROOT / "samples" / tag).glob("*.png") if not p.stem.endswith("_mask"))
pick = st.sidebar.selectbox("Or choose a sample test image", samples, format_func=lambda p: p.stem)

img = Image.open(up or pick).convert("RGB")
pred = predict(tag, img) >= thr
small = np.array(img.resize((128, 128), Image.BILINEAR))
overlay = small.copy()
overlay[pred] = (0.5 * overlay[pred] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)

views = [("Original", small)]
if up is None:
    gt = np.array(Image.open(pick.with_name(pick.stem + "_mask.png")).resize((128, 128), Image.NEAREST)) > 127
    views.append(("Ground truth", gt.astype(np.uint8) * 255))
views += [("Prediction", pred.astype(np.uint8) * 255), ("Overlay", overlay)]
for col, (title, arr) in zip(st.columns(len(views)), views):
    col.subheader(title)
    col.image(arr, width=300)

if up is None:
    inter, total = (gt & pred).sum(), gt.sum() + pred.sum()
    union = (gt | pred).sum()
    st.metric("Dice", f"{(2 * inter + 1e-7) / (total + 1e-7):.3f}")
    st.metric("IoU", f"{(inter + 1e-7) / (union + 1e-7):.3f}")
