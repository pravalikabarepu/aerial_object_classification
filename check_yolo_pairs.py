
from pathlib import Path

dataset_path = Path(
    "data/object_detection/object_detection_Dataset"
)

image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

for split in ["train", "valid", "test"]:
    images_dir = dataset_path / split / "images"
    labels_dir = dataset_path / split / "labels"

    images = {
        file.stem
        for file in images_dir.iterdir()
        if file.suffix.lower() in image_extensions
    }

    labels = {
        file.stem
        for file in labels_dir.glob("*.txt")
    }

    missing_labels = images - labels
    missing_images = labels - images

    print(f"\n{split.upper()} DATASET")
    print("-" * 35)
    print("Images:", len(images))
    print("Labels:", len(labels))
    print("Images without labels:", len(missing_labels))
    print("Labels without images:", len(missing_images))

    if not missing_labels and not missing_images:
        print("Result: All image-label pairs matched.")
    else:
        print("Result: Some pairs need inspection.")
