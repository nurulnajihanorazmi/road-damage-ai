# 🚧 AI-Based Road Damage Detection System

This project is an AI-powered system for detecting road surface damages such as potholes, cracks, and manholes using YOLOv11 object detection models through an interactive web interface.

The system also enables comparative analysis of model architectures and data augmentation techniques to evaluate performance differences.

---

## 🎯 Objective

To develop a computer vision system that can automatically detect and classify road surface damages to support smart road maintenance and infrastructure monitoring.

---

## 📌 Note

This project is part of my Master's (MBIA) research work.  
The full dataset is currently private and will be made available after submission.

---

## 📊 Dataset

- Total images: **1050 images**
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
- Training includes:
  - Data augmentation was applied during training to improve robustness against variations such as lighting, scale, and orientation.
  - No augmentation is applied during inference.

---

## 📌 Features

1. 🔍 Road damage detection:
   - Potholes
   - Cracks
   - Manholes

2. 🔄 Data augmentation analysis:
   - Compare YOLO11n trained with and without augmentation

3. 🧠 Model comparison:
   - Compare YOLO11n and YOLO11m (both trained with augmentation)

4. 🖥️ Interactive Streamlit web interface for image-based inference

---

## 🧠 Models Used

| Model | Purpose |
|------|--------|
| YOLO11n (No Augmentation) | Used to evaluate the impact of training without augmentation |
| YOLO11n (Augmented) | Baseline model for performance evaluation |
| YOLO11m (Augmented) | Larger model used for accuracy comparison |

---

## ⚡ Model Format Comparison

A performance comparison was conducted between PyTorch (.pt) and ONNX runtime.

### Results:
- PyTorch (.pt): **0.8137 sec**  
- ONNX Runtime: **0.2326 sec**  

ONNX achieved approximately **3.5× faster inference** compared to PyTorch on CPU.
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

The project evaluates performance differences between CPU and GPU across training and inference stages.

### GPU (Training Phase)
Model training was conducted using **Google Colab GPU**, leveraging parallel processing capabilities to accelerate computation.  
GPUs are highly efficient for deep learning tasks due to their ability to perform thousands of operations simultaneously, which significantly reduces training time, especially when using multiple epochs and large datasets.

### CPU (Inference Phase)
The deployed Streamlit application performs inference on a **local CPU environment**.  
Unlike GPUs, CPUs process operations sequentially, resulting in slower inference times. All reported inference timings in this project are based on CPU execution.

### Performance Insight
The results highlight a clear trade-off:
- **GPU** is optimal for training and computationally intensive tasks  
- **CPU** is sufficient for deployment and real-world usage, particularly when combined with optimized runtimes such as ONNX  

Although GPU inference was not implemented in this system, it is expected to further reduce latency compared to CPU-based inference.

This demonstrates the importance of selecting appropriate hardware and runtime optimizations across different stages of the machine learning pipeline.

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
