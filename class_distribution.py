
import os
import matplotlib.pyplot as plt

# Dataset location
DATASET_PATH = "data/classification/classification_dataset"

# Categories
categories = ["bird", "drone"]

# Store image counts
image_counts = []

for category in categories:

    total = 0

    for split in ["train", "valid", "test"]:

        folder_path = os.path.join(
            DATASET_PATH, split, category
        )

        images = [
            file for file in os.listdir(folder_path)
            if file.lower().endswith(
                (".jpg", ".jpeg", ".png")
            )
        ]

        total += len(images)

    image_counts.append(total)

# Calculate percentages
total_images = sum(image_counts)

percentages = [
    (count / total_images) * 100
    for count in image_counts
]

# Print results
print("CLASS DISTRIBUTION")
print("-" * 35)

for category, count, percentage in zip(
    categories, image_counts, percentages
):
    print(
        f"{category.capitalize()}: "
        f"{count} images ({percentage:.2f}%)"
    )

# Create bar chart
plt.figure(figsize=(8, 5))

bars = plt.bar(
    ["Bird", "Drone"],
    image_counts
)

plt.title("Bird vs Drone - Class Distribution")
plt.xlabel("Classes")
plt.ylabel("Number of Images")

plt.bar_label(bars, fmt="%d", padding=4)

plt.tight_layout()

# Save graph
plt.savefig(
    "class_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
