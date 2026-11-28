
import os
from PIL import Image
from collections import Counter

# Dataset path
DATASET_PATH = "data/classification/classification_dataset"

splits = ["train", "valid", "test"]
categories = ["bird", "drone"]

image_extensions = (".jpg", ".jpeg", ".png")

dimension_counts = Counter()
color_modes = Counter()

total_images = 0
corrupted_images = 0

print("=" * 60)
print("IMAGE DIMENSION ANALYSIS")
print("=" * 60)

for split in splits:

    print(f"\n{split.upper()} DATASET")

    for category in categories:

        folder_path = os.path.join(
            DATASET_PATH, split, category
        )

        for filename in os.listdir(folder_path):

            if filename.lower().endswith(image_extensions):

                image_path = os.path.join(
                    folder_path, filename
                )

                try:
                    with Image.open(image_path) as img:

                        width, height = img.size

                        dimension_counts[(width, height)] += 1
                        color_modes[img.mode] += 1

                        total_images += 1

                except Exception:
                    corrupted_images += 1

print("\nIMAGE DIMENSIONS")
print("-" * 60)

for dimensions, count in dimension_counts.most_common(10):

    print(
        f"Width: {dimensions[0]}, "
        f"Height: {dimensions[1]} "
        f"| Count: {count}"
    )

print("\nCOLOR MODE DISTRIBUTION")
print("-" * 60)

for mode, count in color_modes.items():
    print(f"{mode}: {count} images")

print("\nFINAL SUMMARY")
print("-" * 60)

print("Total readable images:", total_images)
print("Unique image dimensions:", len(dimension_counts))
print("Corrupted images:", corrupted_images)

print("=" * 60)
