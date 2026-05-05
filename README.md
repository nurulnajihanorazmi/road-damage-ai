<img width="300" height="105" alt="image" src="https://github.com/user-attachments/assets/5820fb10-0aa6-4564-9bbb-0834e1f44669" /># 🚧 AI-Based Road Damage Detection System

This project is an AI-powered system for detecting road surface damages such as potholes, cracks, and manholes using YOLOv11 object detection models through an interactive web interface.

The system focuses on analyzing the impact of data augmentation on model performance using a controlled experimental setup.

---

## 🎯 Objective

To develop a computer vision system that can automatically detect and classify road surface damages and evaluate how data augmentation improves model generalization and performance.

---

## 📌 Note

This project is part of my Master's (MBIA) research work.  
The full dataset is currently private and will be made available after submission.

---

## 📊 Dataset

- Total images: **1000 images**
- Source: **Self-collected dataset**
- Location: **Kuala Lumpur area**
- Devices used:
  - Smartphone camera 📱
  - Dashcam 🚗

---

### 🎯 Why self-collected?

The dataset was collected manually to:
- Capture real-world road conditions
- Ensure dataset relevance to local infrastructure
- Obtain multiple viewpoints and lighting conditions

---

## 🏷️ Classes

The dataset consists of **3 classes**:

- Crack
- Pothole
- Manhole

The dataset is **balanced across all classes**, which is important to:
- Avoid model bias
- Improve detection performance
- Ensure fair learning across categories

---

## 🏷️ Annotation

All images were annotated using **Roboflow**:

- Bounding boxes were drawn for each object
- Labels assigned for each class
- Dataset was exported in YOLO format

---

## 🧠 Model Training

Model training was performed using **Google Colab**:

- Framework: **Ultralytics YOLOv11**
- GPU acceleration enabled
- Training strategy:
   - With data augmentation
   - Without data augmentation

👉 This allows a controlled comparison to isolate the effect of data augmentation.

---

## 🧠 Models Used

| Model | Purpose |
|------|--------|
| YOLO11s (No Augmentation) | Baseline model |
| YOLO11s (Augmented) | Improved model for comparison |

---

## 📊 Key Findings
- Data augmentation significantly improves:
   - Recall
   - mAP performance
- Non-augmented model shows:
   - Slightly higher precision
   - Lower generalization ability
- Augmented model is more suitable for:
   - Real-world deployment

---

## ⚡ Model Format Comparison

- Performance comparison on CPU:
   - PyTorch (.pt): 0.9106 sec
   - ONNX Runtime: 0.2430 sec
👉 ONNX achieved approximately **faster inference** compared to PyTorch on CPU.
This highlights the importance of using optimized model formats for real-time deployment scenarios.

### OpenVINO (Discussion)

OpenVINO is an Intel-optimized inference framework designed to further improve CPU performance through:
- Graph optimization  
- Layer fusion  
- Hardware-specific acceleration  

Due to environment compatibility limitations, OpenVINO was not fully implemented.  
However, it is expected to outperform ONNX in CPU-based deployment scenarios.

---

## ⚡ CPU vs GPU Performance
- GPU (Training)
   - Faster training due to parallel processing
- CPU (Inference)
   - Slower but practical for deployment

This project evaluates performance differences between CPU and GPU across training and inference stages.

### GPU (Training & Inference in Colab)
Model training and GPU-based inference were conducted using Google Colab GPU, leveraging parallel processing to accelerate computation.
GPUs are highly efficient for deep learning tasks because they can perform thousands of operations simultaneously, which significantly reduces training time and inference latency.

### CPU (Inference in Colab & Local Deployment)
Inference was also tested on Colab CPU to provide a direct comparison with GPU results.
Additionally, the deployed Streamlit application performs inference on a local CPU environment.
Unlike GPUs, CPUs process operations sequentially, resulting in slower inference times. However, CPU-based deployment is more practical in real-world scenarios since it is widely accessible and does not require specialized hardware.

---

## 🖥️ Features
- 🔍 Road damage detection (3 classes)
- 🔄 Data augmentation comparison
- ⚡ Runtime performance comparison
- 🖥️ Streamlit dashboard for inference

---

## 🏗️ Project Structure

## ⚙️ Installation

1. Create virtual environment:

```bash
python -m venv .venv
```

2. Activate environment:
```bash
.venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install streamlit ultralytics opencv-python numpy onnxruntime
```

## 🚀 Run the Application
```bash
streamlit run app/app.py
```

Then open in browser:
http://localhost:8501

---

## 📌 Model Files

Due to file size limitations, trained model files (.pt, .onnx) are not included in this repository.

They can be provided upon request.
