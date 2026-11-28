
from pathlib import Path

DATASET_PATH = Path(
    "data/object_detection/object_detection_Dataset"
)

splits = ["train", "valid", "test"]

total_files = 0
total_boxes = 0
invalid_lines = []
invalid_classes = []

for split in splits:
    labels_path = DATASET_PATH / split / "labels"

    print(f"\nChecking {split.upper()} labels...")

    label_files = list(labels_path.glob("*.txt"))
    total_files += len(label_files)

    for file in label_files:
        with open(file, "r") as f:
            for line_number, line in enumerate(f, start=1):
                values = line.strip().split()

                if not values:
                    continue

                if len(values) != 5:
                    invalid_lines.append(
                        (str(file), line_number, line.strip())
                    )
                    continue

                try:
                    class_id = int(values[0])
                    coordinates = [float(x) for x in values[1:]]

                    if class_id not in [0, 1]:
                        invalid_classes.append(
                            (str(file), line_number, class_id)
                        )

                    if not all(0 <= x <= 1 for x in coordinates):
                        invalid_lines.append(
                            (str(file), line_number, line.strip())
                        )

                    total_boxes += 1

                except ValueError:
                    invalid_lines.append(
                        (str(file), line_number, line.strip())
                    )

    print("Label files:", len(label_files))

print("\n" + "=" * 45)
print("YOLO DATASET VALIDATION SUMMARY")
print("=" * 45)

print("Total label files:", total_files)
print("Total bounding boxes:", total_boxes)
print("Invalid annotation lines:", len(invalid_lines))
print("Invalid class IDs:", len(invalid_classes))

if not invalid_lines and not invalid_classes:
    print("\nAll checked annotations passed validation!")
else:
    print("\nPlease inspect the invalid annotations.")
    print("Invalid lines:", invalid_lines[:5])
    print("Invalid classes:", invalid_classes[:5])
