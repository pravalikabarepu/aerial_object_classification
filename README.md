# Aerial Object Classification & Detection

An AI-based computer vision project that classifies aerial images as **Bird** or **Drone** and detects objects using deep learning models.

## Project Overview

This project combines image classification and object detection to distinguish birds from drones in aerial images.

It uses:
- Custom Convolutional Neural Network (CNN)
- MobileNetV2 Transfer Learning
- YOLOv8 Object Detection
- Streamlit Web Application

## Project Objectives

- Classify uploaded images as Bird or Drone.
- Compare a custom CNN with a pretrained MobileNetV2 model.
- Detect and locate birds and drones using YOLOv8.
- Display prediction confidence and detection results through a Streamlit application.

## Technologies Used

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

## Dataset Information

### Image Classification Dataset

| Dataset | Bird | Drone | Total |
|---|---:|---:|---:|
| Training | 1,414 | 1,248 | 2,662 |
| Validation | 217 | 225 | 442 |
| Testing | 121 | 94 | 215 |
| **Total** | **1,752** | **1,567** | **3,319** |

Images are resized to 224 × 224 pixels for classification.

### Object Detection Dataset

- Classes: Bird and Drone
- Class ID 0: Bird
- Class ID 1: Drone
- Dataset annotations use YOLO format.

## Models Developed

### 1. Custom CNN

A CNN developed from scratch using convolution, pooling, Global Average Pooling, dense layers and dropout.

**Test Accuracy: 80.47%**

### 2. MobileNetV2

A pretrained MobileNetV2 model using transfer learning for Bird vs Drone classification.

**Test Accuracy: 96.74%**

### 3. YOLOv8

YOLOv8 was trained for Bird and Drone object detection.

**Test Results:**
- Precision: 86.6%
- Recall: 80.4%
- mAP@50: 82.4%
- mAP@50–95: 54.4%

## Model Comparison

| Model | Test Accuracy |
|---|---:|
| Custom CNN | 80.47% |
| MobileNetV2 | 96.74% |

MobileNetV2 achieved higher test accuracy than the custom CNN on the evaluated test dataset.

## Streamlit Application

The application provides three main sections:

1. **Project Overview:** Dataset details, model performance and visualizations.
2. **Image Classification:** Predicts whether an uploaded image contains a Bird or Drone.
3. **Object Detection:** Detects and displays Bird and Drone bounding boxes using YOLOv8.

## Project Structure

```text
aerial_object_classification/
│
├── app.py
├── custom_cnn.py
├── data_processing.py
├── train_model.py
├── train_mobilenetv2.py
├── yolo_inference.py
├── train_yolo.py
├── compare_models.py
│
├── data/
│   ├── classification/
│   └── object_detection/
│
├── models/
│   ├── best_custom_cnn.keras
│   ├── best_mobilenetv2.keras
│   └── final_custom_cnn.keras
│
├── runs/
│   └── object_detection/
│       └── bird_drone_yolov8n/
│           └── weights/
│               └── best.pt
│
└── reports/
    ├── model_comparison.csv
    ├── model_accuracy_comparison.png
    └── model_loss_comparison.png
```

## How to Run the Application

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Folder

```bash
cd aerial_object_classification
```

### 3. Install Dependencies

Install the required Python packages in the appropriate environment.

```bash
pip install streamlit tensorflow numpy pillow scikit-learn matplotlib plotly ultralytics
```

Note: This project uses a separate Python environment for YOLOv8 inference. Configure the YOLO Python executable path in `app.py` to match your system.

### 4. Run Streamlit

```bash
streamlit run app.py
```

## Results

The project achieved:
- 96.74% test accuracy using MobileNetV2.
- 80.47% test accuracy using Custom CNN.
- 82.4% YOLOv8 mAP@50 on the object detection test set.

These results represent performance on the evaluated datasets and do not guarantee accuracy on every real-world image.

## Conclusion

This project demonstrates the application of deep learning and computer vision techniques for bird and drone classification and object detection. It compares custom CNN development with transfer learning and integrates YOLOv8 into a Streamlit application for interactive predictions.

## Future Enhancements

- Improve performance on challenging images.
- Expand the dataset with more diverse examples.
- Explore model optimization for faster inference.
- Improve the application's user interface and reporting features.