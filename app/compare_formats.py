import cv2
import numpy as np
import time
from ultralytics import YOLO
import onnxruntime as ort

# ===== LOAD IMAGE =====
image = cv2.imread("test_images/mixed_damage1.jpg")

# ===== LOAD PT =====
model_pt = YOLO("model/best_yolov11s_aug.pt")

# ===== LOAD ONNX =====
onnx_session = ort.InferenceSession("model/best_yolov11s_aug.onnx")

# ===== PREPROCESS =====
def preprocess(image):
    img = cv2.resize(image, (832, 832))
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0)
    return img

input_data = preprocess(image)

# ===== PT =====
start = time.time()
model_pt(image)
time_pt = time.time() - start

# ===== ONNX =====
start = time.time()
onnx_session.run(None, {"images": input_data})
time_onnx = time.time() - start

# ===== RESULT =====
print("===== FORMAT COMPARISON =====")
print(f"PyTorch (.pt): {time_pt:.4f} sec")
print(f"ONNX Runtime : {time_onnx:.4f} sec")