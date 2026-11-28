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

The Streamlit application provides an interactive interface with three sections:

1. **Project Overview:** Displays dataset statistics, model comparison, evaluation metrics, and visualizations.
2. **Image Classification:** Allows users to upload an image and classify it as Bird or Drone using the trained MobileNetV2 model.
3. **Object Detection:** Uses the trained YOLOv8 model to identify birds and drones, draw bounding boxes, and display detection confidence.

## 8. Project Structure

```text
aerial_object_classification/
│
├── app.py
├── custom_cnn.py
├── data_processing.py
├── dataset_inspection.py
├── eda_visualization.py
├── class_distribution.py
├── image_dimension_analysis.py
├── train_model.py
├── evaluate_model.py
├── train_mobilenetv2.py
├── evaluate_mobilenetv2.py
├── compare_models.py
├── train_yolo.py
├── yolo_inference.py
├── check_yolo_pairs.py
├── validate_yolo_dataset.py
│
├── reports/
│   ├── model_comparison.csv
│   ├── model_accuracy_comparison.png
│   ├── model_loss_comparison.png
│   └── prediction_comparison.png
│
├── data/
├── models/
├── runs/
├── requirements.txt
├── .gitignore
└── README.md
```

**Note:** The `data/`, `models/`, and `runs/` directories contain large datasets and trained model files. They are excluded from GitHub using `.gitignore`.

## 9. Installation and Setup

### Prerequisites

- Python
- Anaconda or Miniconda
- Git

### Clone the Repository

```bash
git clone https://github.com/pravalikabarepu/aerial_object_classification.git
```

Navigate to the project directory:

```bash
cd aerial_object_classification
```

### Install Main Application Dependencies

```bash
pip install -r requirements.txt
```

The main Streamlit application uses TensorFlow and other dependencies in the main Python environment.

### Set Up the YOLO Environment

YOLO inference uses a separate Python environment with Python 3.11.

Create the environment:

```bash
conda create -n yolo_env python=3.11 -y
```

Activate it:

```bash
conda activate yolo_env
```

Install YOLO dependencies:

```bash
pip install ultralytics
```

The trained YOLOv8 weights and classification model weights must be obtained separately and placed in their expected project directories.

The datasets are also required if you want to reproduce model training and evaluation.

## 10. Running the Application

Activate the main environment:

```bash
conda activate base
```

Navigate to the project folder:

```bash
cd aerial_object_classification
```

Run the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your default web browser.

**Important:** The current local YOLO inference configuration uses a Windows-specific path to the `yolo_env` Python executable. Users on other computers or operating systems must update that configuration accordingly.

## 11. Limitations

- Model predictions depend on image quality, lighting, background, and object appearance.
- The models were evaluated using the available datasets; performance may differ on new real-world images.
- Classification predicts one primary image class, whereas YOLOv8 identifies object locations using bounding boxes.
- The trained models and datasets are not included in the GitHub repository and must be obtained separately.
- Prediction confidence does not guarantee that every prediction is correct.

## 12. Future Enhancements

- Expand the dataset with more diverse bird and drone images.
- Improve model generalization through additional training data.
- Optimize inference speed.
- Add support for video-based classification and detection.
- Improve the deployment process for different operating systems.

## 13. Conclusion

This project demonstrates the application of deep learning and computer vision to aerial image classification and object detection.

The custom CNN achieved 80.47% test accuracy, while MobileNetV2 achieved 96.74% test accuracy. YOLOv8 achieved 82.4% mAP@50 on the object detection test dataset.

The Streamlit application combines these models into an interactive interface for exploring image classification and object detection results.

The project provides practical experience in dataset preparation, deep learning model development, transfer learning, object detection, model evaluation, and application development.

## 14. Author

**Developed as an academic machine learning and computer vision project.**

GitHub: https://github.com/pravalikabarepu

Project Repository
