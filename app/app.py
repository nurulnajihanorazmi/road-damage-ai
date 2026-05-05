import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
import time
import torch

st.set_page_config(layout="wide")

st.title("🚧 Road Damage Detection System")
st.write("Comparison of YOLOv11s trained with and without data augmentation.")

# ===== DEVICE CHECK =====
device = "GPU" if torch.cuda.is_available() else "CPU"
st.caption(f"Running on: {device}")

# ===== LOAD MODELS =====
model_noaug = YOLO("model/best_yolov11s_noaug.pt")
model_aug = YOLO("model/best_yolov11s_aug.pt")

# ===== SAMPLE IMAGE =====
st.subheader("Use Sample Image")

sample = st.selectbox(
    "Choose a sample image",
    [
        "None",
        "Pothole Example",
        "Crack Example",
        "Manhole Example",
        "Mixed Damage Example"
    ]
)

image = None

if sample == "Pothole Example":
    image = cv2.imread("test_images/pothole1.jpg")

elif sample == "Crack Example":
    image = cv2.imread("test_images/crack1.jpg")

elif sample == "Manhole Example":
    image = cv2.imread("test_images/manhole1.jpg")

elif sample == "Mixed Damage Example":
    image = cv2.imread("test_images/mixed_damage1.jpg")

# ===== UPLOAD IMAGE =====
uploaded_file = st.file_uploader("Or upload your own image", type=["jpg", "png", "jpeg"])

if uploaded_file:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)

# ===== RUN DETECTION =====
if image is not None:

    st.subheader("Original Image")
    st.image(image, width="stretch")

    col1, col2 = st.columns(2)

    # ===== NO AUG MODEL =====
    start = time.time()
    results_noaug = model_noaug(image, conf=0.25)
    time_noaug = time.time() - start

    # ===== AUG MODEL =====
    start = time.time()
    results_aug = model_aug(image, conf=0.25)
    time_aug = time.time() - start

    # ===== DISPLAY NO AUG =====
    with col1:
        st.subheader("YOLOv11s (No Augmentation)")
        st.image(results_noaug[0].plot(), width="stretch")
        st.info(f"Inference Time: {time_noaug:.3f} sec ({device})")

        boxes = results_noaug[0].boxes

        if boxes is not None and len(boxes) > 0:
            st.success(f"Detected {len(boxes)} object(s)")
            for box in boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                label = model_noaug.names[cls]
                st.write(f"{label}: {conf:.2f}")
        else:
            st.warning("No objects detected")

    # ===== DISPLAY AUG =====
    with col2:
        st.subheader("YOLOv11s (With Augmentation)")
        st.image(results_aug[0].plot(), width="stretch")
        st.info(f"Inference Time: {time_aug:.3f} sec ({device})")

        boxes = results_aug[0].boxes

        if boxes is not None and len(boxes) > 0:
            st.success(f"Detected {len(boxes)} object(s)")
            for box in boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                label = model_aug.names[cls]
                st.write(f"{label}: {conf:.2f}")
        else:
            st.warning("No objects detected")