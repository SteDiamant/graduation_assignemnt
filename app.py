import streamlit as st
import cv2 as cv
import numpy as np
from PIL import Image
import scipy.ndimage as ndi
import matplotlib.pyplot as plt

# =========================================================
# Image processing functions
# =========================================================

def to_grayscale(img, _):
    return cv.cvtColor(img, cv.COLOR_RGB2GRAY)

def sobel_gradient(img, ksize):
    sx = cv.Sobel(img, cv.CV_64F, 1, 0, ksize=ksize)
    sy = cv.Sobel(img, cv.CV_64F, 0, 1, ksize=ksize)
    return np.sqrt(sx ** 2 + sy ** 2)

def gaussian_blur(img, sigma):
    return ndi.gaussian_filter(img, sigma=sigma)

def canny_edges(img, low_thresh):
    img8 = cv.convertScaleAbs(img)
    return cv.Canny(img8, low_thresh, low_thresh * 2)

def binary_threshold(img, thresh):
    img8 = cv.convertScaleAbs(img)
    _, out = cv.threshold(img8, thresh, 255, cv.THRESH_BINARY)
    return out

# =========================================================
# Streamlit UI
# =========================================================

st.set_page_config(layout="wide")
st.title("User-Scheduled Image Processing Pipeline")

uploaded = st.file_uploader(
    "Upload an image",
    type=["png", "jpg", "jpeg"]
)

if uploaded is None:
    st.info("Upload an image to begin.")
    st.stop()

original = np.array(Image.open(uploaded).convert("RGB"))

# =========================================================
# Controller inputs
# =========================================================

st.sidebar.header("Pipeline Controllers")
st.sidebar.caption("Execution order: 0 = disabled, positive integer = step")

# ---- Grayscale ----
st.sidebar.subheader("Grayscale")
gray_order = st.sidebar.number_input(
    "Execution order (Grayscale)",
    min_value=0,
    value=1,
    step=1
)

# ---- Sobel ----
st.sidebar.subheader("Sobel Gradient")
sobel_order = st.sidebar.number_input(
    "Execution order (Sobel)",
    min_value=0,
    value=2,
    step=1
)
sobel_ksize = st.sidebar.selectbox(
    "Kernel size",
    options=[3, 5, 7]
)

# ---- Gaussian ----
st.sidebar.subheader("Gaussian Blur")
gaussian_order = st.sidebar.number_input(
    "Execution order (Gaussian)",
    min_value=0,
    value=3,
    step=1
)
gaussian_sigma = st.sidebar.number_input(
    "Sigma",
    min_value=0.1,
    max_value=10.0,
    value=2.0,
    step=0.1
)

# ---- Canny ----
st.sidebar.subheader("Canny Edge Detection")
canny_order = st.sidebar.number_input(
    "Execution order (Canny)",
    min_value=0,
    value=4,
    step=1
)
canny_low = st.sidebar.number_input(
    "Low threshold",
    min_value=0,
    max_value=255,
    value=100
)

# ---- Binary Threshold ----
st.sidebar.subheader("Binary Threshold")
threshold_order = st.sidebar.number_input(
    "Execution order (Threshold)",
    min_value=0,
    value=0,
    step=1
)
threshold_value = st.sidebar.number_input(
    "Threshold value",
    min_value=0,
    max_value=255,
    value=128
)

# =========================================================
# Stage registry
# =========================================================

stages = [
    ("Grayscale", gray_order, None, to_grayscale,
     "Convert RGB image to grayscale"),

    ("Sobel", sobel_order, sobel_ksize, sobel_gradient,
     "Compute gradient magnitude using Sobel filters"),

    ("Gaussian", gaussian_order, gaussian_sigma, gaussian_blur,
     "Reduce noise using Gaussian smoothing"),

    ("Canny", canny_order, canny_low, canny_edges,
     "Detect edges using Canny hysteresis thresholds"),

    ("Threshold", threshold_order, threshold_value, binary_threshold,
     "Generate a binary mask using fixed thresholding"),
]

# =========================================================
# Pipeline validation
# =========================================================

active = [s for s in stages if s[1] > 0]
orders = [s[1] for s in active]

if len(orders) != len(set(orders)):
    st.error(
        "Invalid pipeline configuration: "
        "two or more stages share the same execution order."
    )
    st.stop()

# =========================================================
# Pipeline execution engine
# =========================================================

active.sort(key=lambda x: x[1])

current = original
execution_trace = []

for name, order, param, func, explanation in active:
    current = func(current, param)
    execution_trace.append((order, name, param, explanation))

# =========================================================
# Display
# =========================================================

col1, col2 = st.columns([3, 1])

with col1:
    st.subheader("Pipeline Output")
    fig, ax = plt.subplots()
    ax.imshow(current, cmap="gray")
    ax.axis("off")
    st.pyplot(fig)

with col2:
    st.subheader("Execution Trace")
    if execution_trace:
        for order, name, param, explanation in execution_trace:
            st.markdown(f"**Step {order}: {name}**")
            if param is not None:
                st.caption(f"Parameter: `{param}`")
            st.caption(explanation)
    else:
        st.caption("No stages enabled.")
