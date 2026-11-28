import json
import subprocess
import tempfile
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import tensorflow as tf
from PIL import Image


# -----------------------------------------
# PROJECT PATHS
# -----------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

CLASSIFICATION_MODEL_PATH = (
    PROJECT_DIR / "models" / "best_mobilenetv2.keras"
)

YOLO_SCRIPT_PATH = PROJECT_DIR / "yolo_inference.py"

YOLO_MODEL_PATH = (
    PROJECT_DIR
    / "runs"
    / "object_detection"
    / "bird_drone_yolov8n"
    / "weights"
    / "best.pt"
)

LOCAL_YOLO_PYTHON = (
    Path.home()
    / "anaconda3"
    / "envs"
    / "yolo_env"
    / "python.exe"
)

if LOCAL_YOLO_PYTHON.exists():
    YOLO_PYTHON = LOCAL_YOLO_PYTHON
else:
    YOLO_PYTHON = Path(sys.executable)


# -----------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------

st.set_page_config(
    page_title="Aerial Object Classification",
    page_icon="🦅",
    layout="centered"
)


# -----------------------------------------
# CUSTOM CSS
# -----------------------------------------

st.markdown(
    """
    <style>
    .stApp {
        background-color: #101B2D;
        color: #FFFFFF;
    }

    [data-testid="stSidebar"] {
        background-color: #1B2B42;
    }

    h1, h2, h3 {
        color: #35C6C0 !important;
        font-weight: 700;
    }

    p, label, span, li {
        color: #FFFFFF;
    }

    [data-testid="stSidebar"] * {
        color: #FFFFFF;
    }

    .stButton > button {
        background-color: #35C6C0;
        color: #101B2D !important;
        border-radius: 8px;
        border: none;
        padding: 10px 25px;
        font-weight: bold;
    }

    .stButton > button:hover {
        background-color: #70E1D8;
        color: #101B2D !important;
    }

    div[data-testid="stMetric"] {
        background-color: #1B2B42;
        border: 1px solid #35C6C0;
        padding: 15px;
        border-radius: 10px;
    }

    div[data-testid="stMetricValue"] {
        color: #35C6C0;
    }

    [data-testid="stFileUploader"] {
        background-color: #1B2B42;
        border-radius: 10px;
        padding: 10px;
    }

    .stCaption {
        color: #B8C7D9 !important;
    }

    hr {
        border-color: #40536D;
    }

    [data-testid="stDownloadButton"] button {
        background-color: #35C6C0 !important;
        color: #000000 !important;
        font-weight: bold !important;
    }

    [data-testid="stDownloadButton"] button * {
        color: #000000 !important;
        fill: #000000 !important;
    }

    [data-testid="stDownloadButton"] button:hover {
        background-color: #70E1D8 !important;
        color: #000000 !important;
    }
    /* Improve Streamlit alert text visibility */

/* Remove alert background and keep readable text */
[data-testid="stAlert"],
[data-testid="stAlert"] > div {
    background: transparent !important;
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
}




/* Streamlit file uploader - dark theme */
[data-testid="stFileUploaderDropzone"] {
    background: #1e293b !important;
    background-color: #1e293b !important;
    border: 1px dashed #64748b !important;
    border-radius: 12px !important;
}

/* Upload button */
[data-testid="stFileUploaderDropzone"] button {
    background: #263b55 !important;
    background-color: #263b55 !important;
    color: #ffffff !important;
    border: 1px solid #64748b !important;
    border-radius: 10px !important;
}

/* All text inside the uploader */
[data-testid="stFileUploaderDropzone"] * {
    color: #ffffff !important;
}

/* Keep upload button dark */
[data-testid="stFileUploaderDropzone"] button {
    background: #263b55 !important;
}

/* File uploader information */
[data-testid="stFileUploaderDropzoneInstructions"] {
    color: #ffffff !important;
}

[data-testid="stFileUploaderDropzoneInstructions"] small {
    color: #cbd5e1 !important;
}

    </style>
    """,
    unsafe_allow_html=True
)


# -----------------------------------------
# SIDEBAR NAVIGATION
# -----------------------------------------

with st.sidebar:
    st.title("🦅 Aerial AI")

    st.caption(
        "Bird vs Drone Classification & Detection"
    )

    st.divider()

    st.subheader("Navigation")

    mode = st.radio(
        "Choose Analysis",
        [
            "Project Overview",
            "Image Classification",
            "Object Detection"
        ]
    )

    st.divider()

    st.subheader("Models")

    st.markdown(
        """
        **1. MobileNetV2**

        - Image Classification
        - TensorFlow

        **2. YOLOv8**

        - Object Detection
        - PyTorch
        - Bounding Boxes
        """
    )

    st.divider()

    st.subheader("Technology Stack")

    st.write(
        "Python • TensorFlow • PyTorch • "
        "YOLOv8 • Streamlit"
    )

    st.caption("Academic Project | 2026")


# -----------------------------------------
# LOAD MOBILENETV2 MODEL
# -----------------------------------------

@st.cache_resource
def load_classification_model():
    if not CLASSIFICATION_MODEL_PATH.exists():
        raise FileNotFoundError(
            "Classification model not found: "
            f"{CLASSIFICATION_MODEL_PATH}"
        )

    return tf.keras.models.load_model(
        str(CLASSIFICATION_MODEL_PATH)
    )


# -----------------------------------------
# APPLICATION HEADER
# -----------------------------------------

st.title("🦅 Aerial Object Classification & Detection")


# =========================================
# PROJECT OVERVIEW
# =========================================

if mode == "Project Overview":

    st.header("📊 Project Overview")

    st.write(
        "Bird vs Drone classification and object detection "
        "using deep learning techniques."
    )

    st.divider()

    # Dataset statistics
    st.subheader("📁 Classification Dataset")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Training Images", "2,662")

    with col2:
        st.metric("Validation Images", "442")

    with col3:
        st.metric("Testing Images", "215")

    st.divider()

    # Classification model performance
    st.subheader("🧠 Classification Model Performance")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Custom CNN Accuracy", "80.47%")

    with col2:
        st.metric("MobileNetV2 Accuracy", "96.74%")

    st.caption(
        "Accuracy measured on the independent classification test set."
    )

    st.divider()

    # Object detection performance
    st.subheader("🎯 YOLOv8 Object Detection Performance")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Precision", "86.6%")

    with col2:
        st.metric("Recall", "80.4%")

    with col3:
        st.metric("mAP@50", "82.38%")

    with col4:
        st.metric("mAP@50-95", "54.37%")

    st.caption(
        "YOLOv8 metrics measured on the independent detection test set."
    )

    st.divider()

    # =====================================
    # PROJECT PERFORMANCE CHARTS
    # =====================================

    st.subheader("📊 Classification Accuracy Comparison")

    classification_data = pd.DataFrame(
        {
            "Model": ["Custom CNN", "MobileNetV2"],
            "Accuracy": [80.47, 96.74]
        }
    )

    fig1 = px.bar(
        classification_data,
        x="Model",
        y="Accuracy",
        color="Model",
        color_discrete_sequence=["#35C6C0", "#4F8EF7"],
        text="Accuracy",
        range_y=[0, 100]
    )

    fig1.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig1.update_layout(
        showlegend=False,
        yaxis_title="Accuracy (%)",
        xaxis_title="",
        plot_bgcolor="#101B2D",
        paper_bgcolor="#101B2D",
        font_color="white"
    )

    st.plotly_chart(fig1, use_container_width=True)

    st.divider()

    # YOLOv8 performance chart
    st.subheader("🎯 YOLOv8 Performance Metrics")

    yolo_data = pd.DataFrame(
        {
            "Metric": [
                "Precision",
                "Recall",
                "mAP@50",
                "mAP@50-95"
            ],
            "Score": [86.6, 80.4, 82.38, 54.37]
        }
    )

    fig2 = px.bar(
        yolo_data,
        x="Metric",
        y="Score",
        color="Metric",
        color_discrete_sequence=[
            "#35C6C0",
            "#4F8EF7",
            "#8B72D9",
            "#E6A23C"
        ],
        text="Score",
        range_y=[0, 100]
    )

    fig2.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig2.update_layout(
        showlegend=False,
        yaxis_title="Score (%)",
        xaxis_title="",
        plot_bgcolor="#101B2D",
        paper_bgcolor="#101B2D",
        font_color="white"
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    # Dataset distribution
    st.subheader("🐦 Classification Dataset Distribution")

    dataset_data = pd.DataFrame(
        {
            "Class": ["Bird", "Drone"],
            "Images": [1752, 1567]
        }
    )

    fig3 = px.bar(
        dataset_data,
        x="Class",
        y="Images",
        color="Class",
        color_discrete_sequence=["#35C6C0", "#4F8EF7"],
        text="Images"
    )

    fig3.update_traces(textposition="outside")

    fig3.update_layout(
        showlegend=False,
        yaxis_title="Number of Images",
        xaxis_title="",
        plot_bgcolor="#101B2D",
        paper_bgcolor="#101B2D",
        font_color="white"
    )

    st.plotly_chart(fig3, use_container_width=True)

    # =====================================
    # CONFUSION MATRIX VISUALIZATION
    # =====================================

    st.divider()

    st.subheader("📌 Classification Confusion Matrices")

    col1, col2 = st.columns(2)

    class_labels = ["Bird", "Drone"]

    custom_cnn_matrix = [
        [111, 10],
        [32, 62]
    ]

    mobilenet_matrix = [
        [117, 4],
        [3, 91]
    ]

    with col1:
        st.markdown("### Custom CNN")

        fig_cnn = go.Figure(
            data=go.Heatmap(
                z=custom_cnn_matrix,
                x=class_labels,
                y=class_labels,
                colorscale="Teal",
                text=custom_cnn_matrix,
                texttemplate="%{text}",
                showscale=False
            )
        )

        fig_cnn.update_layout(
            xaxis_title="Predicted Class",
            yaxis_title="Actual Class",
            paper_bgcolor="#101B2D",
            plot_bgcolor="#101B2D",
            font_color="white"
        )

        st.plotly_chart(
            fig_cnn,
            use_container_width=True
        )

    with col2:
        st.markdown("### MobileNetV2")

        fig_mobile = go.Figure(
            data=go.Heatmap(
                z=mobilenet_matrix,
                x=class_labels,
                y=class_labels,
                colorscale="Teal",
                text=mobilenet_matrix,
                texttemplate="%{text}",
                showscale=False
            )
        )

        fig_mobile.update_layout(
            xaxis_title="Predicted Class",
            yaxis_title="Actual Class",
            paper_bgcolor="#101B2D",
            plot_bgcolor="#101B2D",
            font_color="white"
        )

        st.plotly_chart(
            fig_mobile,
            use_container_width=True
        )

    st.caption(
        "Rows represent actual classes and columns represent predicted classes."
    )

    st.divider()

    st.subheader("⚙️ Technologies Used")

    st.markdown(
        """
        - **Programming Language:** Python
        - **Deep Learning:** TensorFlow and PyTorch
        - **Classification:** Custom CNN and MobileNetV2
        - **Object Detection:** YOLOv8
        - **Image Processing:** NumPy and Pillow
        - **Application Development:** Streamlit
        """
    )

    st.divider()

    st.success(
        "Project includes image classification and "
        "object detection modules."
    )


# =========================================
# IMAGE CLASSIFICATION AND OBJECT DETECTION
# =========================================

else:

    # Clear / reset uploaded image
    if st.button("🔄 Clear / Start New Prediction"):
        if "image_uploader" in st.session_state:
            del st.session_state["image_uploader"]
        st.rerun()

    uploaded_file = st.file_uploader(
        "Upload an Image",
        type=["jpg", "jpeg", "png"],
        key="image_uploader"
    )

    if uploaded_file is None:
        st.info("Please upload a Bird or Drone image to begin.")

    else:
        try:
            image = Image.open(uploaded_file).convert("RGB")

            st.subheader("Uploaded Image")

            st.image(
                image,
                caption="Image selected for analysis",
                use_container_width=True
            )

        except Exception as e:
            st.error(f"Unable to open the uploaded image: {e}")
            st.stop()

        # =====================================
        # IMAGE CLASSIFICATION
        # =====================================

        if mode == "Image Classification":

            st.info(
                "MobileNetV2 classifies the uploaded image "
                "as Bird or Drone."
            )

            if st.button("Classify Image"):

                with st.spinner(
                    "Loading MobileNetV2 and analyzing image..."
                ):

                    try:
                        model = load_classification_model()

                        # Prepare image
                        resized_image = image.resize((224, 224))

                        image_array = np.array(
                            resized_image,
                            dtype=np.float32
                        )

                        image_array = image_array / 255.0

                        image_array = np.expand_dims(
                            image_array,
                            axis=0
                        )

                        # Model prediction
                        prediction = float(
                            model.predict(
                                image_array,
                                verbose=0
                            )[0][0]
                        )

                        # Calculate class probabilities
                        drone_probability = prediction * 100
                        bird_probability = (
                            1 - prediction
                        ) * 100

                        if prediction >= 0.5:
                            predicted_class = "Drone"
                            confidence = drone_probability
                        else:
                            predicted_class = "Bird"
                            confidence = bird_probability

                        st.divider()

                        st.subheader("🔍 Classification Results")

                        if predicted_class == "Bird":
                            st.success("🦅 PREDICTION: BIRD")
                        else:
                            st.info("🚁 PREDICTION: DRONE")

                        st.metric(
                            "Prediction Confidence",
                            f"{confidence:.2f}%"
                        )

                        st.progress(confidence / 100)

                        st.divider()

                        st.subheader(
                            "📊 Class Probability Comparison"
                        )

                        col1, col2 = st.columns(2)

                        with col1:
                            st.metric(
                                "🐦 Bird Probability",
                                f"{bird_probability:.2f}%"
                            )
                            st.progress(
                                bird_probability / 100
                            )

                        with col2:
                            st.metric(
                                "🚁 Drone Probability",
                                f"{drone_probability:.2f}%"
                            )
                            st.progress(
                                drone_probability / 100
                            )

                        st.divider()

                        st.caption(
                            "The probabilities represent the model's "
                            "estimated scores for the two classes. "
                            "They are not guarantees of correctness."
                        )

                    except Exception as e:
                        st.error(f"Classification error: {e}")

        # =====================================
        # YOLO OBJECT DETECTION
        # =====================================

        elif mode == "Object Detection":

            st.info(
                "YOLOv8 will identify individual Birds "
                "and Drones and draw bounding boxes "
                "around detected objects."
            )

            if st.button("Detect Objects"):

                # Check required files
                if not YOLO_PYTHON.exists():
                    st.error(
                        "YOLO Python environment not found: "
                        f"{YOLO_PYTHON}"
                    )
                    st.stop()

                if not YOLO_SCRIPT_PATH.exists():
                    st.error(
                        "yolo_inference.py was not found."
                    )
                    st.stop()

                if not YOLO_MODEL_PATH.exists():
                    st.error(
                        f"YOLO model not found: {YOLO_MODEL_PATH}"
                    )
                    st.stop()

                with st.spinner(
                    "YOLOv8 is detecting objects..."
                ):

                    try:
                        with tempfile.TemporaryDirectory() as temp_dir:

                            temp_dir = Path(temp_dir)

                            input_path = (
                                temp_dir / "input_image.jpg"
                            )
                            output_path = (
                                temp_dir / "annotated_image.jpg"
                            )
                            results_path = (
                                temp_dir / "detection_results.json"
                            )

                            # Save uploaded image
                            image.save(input_path, format="JPEG")

                            # Run YOLO in separate environment
                            command = [
                                str(YOLO_PYTHON),
                                str(YOLO_SCRIPT_PATH),
                                "--source",
                                str(input_path),
                                "--output",
                                str(output_path),
                                "--results",
                                str(results_path)
                            ]

                            process = subprocess.run(
                                command,
                                capture_output=True,
                                text=True,
                                timeout=180
                            )

                            if process.returncode != 0:
                                st.error("YOLO detection failed.")
                                if process.stderr:
                                    st.code(process.stderr)
                                elif process.stdout:
                                    st.code(process.stdout)
                                st.stop()

                            # Confirm output files exist
                            if not results_path.exists():
                                raise FileNotFoundError(
                                    "YOLO results JSON was not created."
                                )

                            if not output_path.exists():
                                raise FileNotFoundError(
                                    "YOLO annotated image was not created."
                                )

                            # Read detection results
                            with open(
                                results_path,
                                "r",
                                encoding="utf-8"
                            ) as file:
                                detection_data = json.load(file)

                            total_objects = int(
                                detection_data["total_objects"]
                            )
                            detections = detection_data["detections"]

                            # Display annotated image
                            st.divider()

                            st.subheader(
                                "🔍 Object Detection Result"
                            )

                            annotated_image = Image.open(
                                output_path
                            ).convert("RGB")

                            st.image(
                                annotated_image,
                                caption="YOLOv8 Detection Output",
                                use_container_width=True
                            )

                            # Download annotated image
                            st.download_button(
                                label="📥 Download Annotated Image",
                                data=output_path.read_bytes(),
                                file_name="yolov8_detection_result.jpg",
                                mime="image/jpeg"
                            )

                            # Detection Summary
                            st.divider()

                            st.subheader("📊 Detection Summary")

                            st.metric(
                                "Total Objects Detected",
                                total_objects
                            )

                            bird_count = sum(
                                1 for detection in detections
                                if detection["class"].lower() == "bird"
                            )

                            drone_count = sum(
                                1 for detection in detections
                                if detection["class"].lower() == "drone"
                            )

                            col1, col2 = st.columns(2)

                            with col1:
                                st.metric(
                                    "🐦 Birds Detected",
                                    bird_count
                                )

                            with col2:
                                st.metric(
                                    "🚁 Drones Detected",
                                    drone_count
                                )

                            # Individual Detection Details
                            st.divider()

                            st.subheader(
                                "🔍 Individual Detection Details"
                            )

                            if total_objects > 0:
                                for index, item in enumerate(
                                    detections,
                                    start=1
                                ):
                                    st.write(
                                        f"**Object {index}: "
                                        f"{item['class'].title()}**"
                                    )

                                    st.write(
                                        "Confidence: "
                                        f"{item['confidence']:.2f}%"
                                    )

                            else:
                                st.warning(
                                    "No objects were detected "
                                    "above the confidence threshold."
                                )

                            st.caption(
                                "YOLO confidence scores are model "
                                "estimates, not guarantees of "
                                "correct detection."
                            )

                    except subprocess.TimeoutExpired:
                        st.error(
                            "YOLO detection took too long. "
                            "Please try a smaller image."
                        )

                    except Exception as e:
                        st.error(
                            f"Object detection error: {e}"
                        )


# -----------------------------------------
# FOOTER
# -----------------------------------------

st.divider()

st.markdown(
    """
    <center>
    Developed using TensorFlow, MobileNetV2,
    YOLOv8 and Streamlit
    </center>
    """,
    unsafe_allow_html=True
)
