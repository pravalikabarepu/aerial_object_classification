# Aerial Object Classification & Detection

An AI-based computer vision project that classifies aerial images as **Bird** or **Drone** and detects objects using deep learning models.

## 1. Project Overview

This project combines image classification and object detection to distinguish birds from drones in aerial images.

It uses three deep learning approaches:

- Custom Convolutional Neural Network (CNN)
- MobileNetV2 Transfer Learning
- YOLOv8 Object Detection

A Streamlit web application provides an interactive interface for image classification and object detection.

## 2. Project Objectives

- Classify uploaded images as Bird or Drone.
- Develop a custom CNN model from scratch.
- Apply transfer learning using MobileNetV2.
- Compare classification model performance.
- Detect and locate birds and drones using YOLOv8.
- Display prediction confidence and detection results through Streamlit.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming |
| TensorFlow / Keras | Deep Learning |
| MobileNetV2 | Transfer Learning |
| YOLOv8 | Object Detection |
| OpenCV / Pillow | Image Processing |
| NumPy | Numerical Operations |
| Scikit-learn | Model Evaluation |
| Streamlit | Web Application |
| Matplotlib / Plotly | Visualization |

## 4. Dataset Information

### Image Classification Dataset

The classification dataset contains 3,319 images divided into training, validation, and testing sets.

| Dataset | Bird | Drone | Total |
|---|---:|---:|---:|
| Training | 1,414 | 1,248 | 2,662 |
| Validation | 217 | 225 | 442 |
| Testing | 121 | 94 | 215 |
| **Total** | **1,752** | **1,567** | **3,319** |

Images are resized to 224 × 224 pixels and normalized before model training.

### Object Detection Dataset

- Classes: Bird and Drone
- Class ID 0: Bird
- Class ID 1: Drone
- Annotation format: YOLO

The object detection dataset is separate from the image classification dataset.

## 5. Models Developed

### 5.1 Custom CNN

A convolutional neural network developed from scratch using convolutional layers, max pooling, Global Average Pooling, dense layers, and dropout.

**Test accuracy: 80.47%**

### 5.2 MobileNetV2

A pretrained MobileNetV2 model using transfer learning for Bird vs Drone image classification.

**Test accuracy: 96.74%**

### 5.3 YOLOv8

YOLOv8 was trained to detect and locate birds and drones using bounding boxes.

**Object detection test results:**

| Metric | Result |
|---|---:|
| Precision | 86.6% |
| Recall | 80.4% |
| mAP@50 | 82.4% |
| mAP@50–95 | 54.4% |

## 6. Model Comparison

| Model | Test Accuracy |
|---|---:|
| Custom CNN | 80.47% |
| MobileNetV2 | 96.74% |

MobileNetV2 achieved 16.27 percentage points higher test accuracy than the custom CNN on the evaluated classification test dataset.

## 7. Streamlit Application

The application contains three main sections:

1. **Project Overview:** Dataset information, model performance, and visualizations
