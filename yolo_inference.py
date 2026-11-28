
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import YOLO


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--results", required=True)

    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent

    model_path = (
        project_dir
        / "runs"
        / "object_detection"
        / "bird_drone_yolov8n"
        / "weights"
        / "best.pt"
    )

    if not model_path.exists():
        raise FileNotFoundError(
            f"YOLO model not found: {model_path}"
        )

    model = YOLO(str(model_path))

    predictions = model.predict(
        source=args.source,
        imgsz=416,
        conf=0.25,
        device="cpu",
        verbose=False
    )

    result = predictions[0]

    # Generate image with bounding boxes
    annotated_image = result.plot()

    # YOLO returns a BGR image; convert it to RGB
    annotated_image = annotated_image[:, :, ::-1]

    Image.fromarray(
        np.asarray(annotated_image)
    ).save(args.output)

    # Collect detected object information
    detections = []

    if result.boxes is not None:

        for box in result.boxes:

            class_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())

            class_name = result.names[class_id]

            coordinates = (
                box.xyxy[0]
                .cpu()
                .tolist()
            )

            detections.append({
                "class": class_name,
                "confidence": round(
                    confidence * 100, 2
                ),
                "coordinates": [
                    round(float(value), 2)
                    for value in coordinates
                ]
            })

    output_data = {
        "total_objects": len(detections),
        "detections": detections
    }

    with open(
        args.results,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output_data,
            file,
            indent=4
        )

    print("YOLO inference completed successfully!")


if __name__ == "__main__":
    main()
