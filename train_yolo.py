
import os
from pathlib import Path

# Limit CPU threads
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import torch
from ultralytics import YOLO

# Project directory
PROJECT_DIR = Path(__file__).resolve().parent

# Dataset configuration
DATA_YAML = (
    PROJECT_DIR
    / "data"
    / "object_detection"
    / "object_detection_Dataset"
    / "data.yaml"
)

# Check dataset configuration
if not DATA_YAML.exists():
    raise FileNotFoundError(
        f"Dataset configuration not found: {DATA_YAML}"
    )

# Limit PyTorch CPU threads
torch.set_num_threads(4)

print("=" * 50)
print("BIRD VS DRONE OBJECT DETECTION")
print("=" * 50)

print("Python environment: YOLO")
print("Device: CPU")
print("Dataset:", DATA_YAML)

# Load pretrained YOLOv8 nano model
model = YOLO("yolov8n.pt")

# Train the model
results = model.train(
    data=str(DATA_YAML),
    epochs=30,
    imgsz=416,
    batch=8,
    device="cpu",
    workers=0,
    cache=False,
    project=str(PROJECT_DIR / "runs" / "object_detection"),
    name="bird_drone_yolov8n",
    patience=7,
    save=True,
    plots=False,
    verbose=True
)

print("\nTraining completed successfully!")
print("Best model:",
      PROJECT_DIR / "runs" / "object_detection"
      / "bird_drone_yolov8n" / "weights" / "best.pt")
