import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image


@st.cache_resource
def load():
    return ort.InferenceSession("model.onnx")


st.title("Surface Defect Segmentation")
file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if file:
    img = np.array(Image.open(file).convert("RGB").resize((512, 256)))
    x = (img / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    x = x.transpose(2, 0, 1)[None].astype(np.float32)
    y = load().run(None, {"x": x})[0][0]
    out = img.copy()
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
    for mask, color in zip(y > 0, colors):
        out[mask] = (0.5 * out[mask] + 0.5 * np.array(color)).astype(np.uint8)
    st.image(out)
