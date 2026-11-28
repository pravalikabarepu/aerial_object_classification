
import os

# Correct classification dataset path
DATASET_PATH = os.path.join(
    "data",
    "classification",
    "classification_dataset"
)

# Dataset splits
splits = ["train", "valid", "test"]

# Image categories
categories = ["bird", "drone"]

# Supported image extensions
image_extensions = (".jpg", ".jpeg", ".png")

print("=" * 60)
print("AERIAL OBJECT CLASSIFICATION - DATASET INSPECTION")
print("=" * 60)

total_images = 0

for split in splits:

    print(f"\n{split.upper()} DATASET")

    for category in categories:

        folder_path = os.path.join(
            DATASET_PATH, split, category
        )

        if not os.path.isdir(folder_path):
            print(f"{category}: Folder not found!")
            continue

        images = [
            file for file in os.listdir(folder_path)
            if file.lower().endswith(image_extensions)
        ]

        count = len(images)
        total_images += count

        print(f"{category.capitalize()}: {count} images")

    print("-" * 45)

print(f"\nTotal classification images: {total_images}")

print("=" * 60)
