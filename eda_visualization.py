
import os
import random
import matplotlib.pyplot as plt
from PIL import Image

# Dataset path
DATASET_PATH = "data/classification/classification_dataset/train"

# Image categories
categories = ["bird", "drone"]

# Reproducible random selection
random.seed(42)

# Create visualization
fig, axes = plt.subplots(2, 4, figsize=(14, 7))

fig.suptitle(
    "Sample Images - Bird vs Drone",
    fontsize=16,
    fontweight="bold"
)

for row, category in enumerate(categories):

    folder_path = os.path.join(DATASET_PATH, category)

    image_files = [
        file for file in os.listdir(folder_path)
        if file.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    # Select 4 random images
    selected_images = random.sample(
        image_files,
        min(4, len(image_files))
    )

    for col, image_name in enumerate(selected_images):

        image_path = os.path.join(folder_path, image_name)

        image = Image.open(image_path).convert("RGB")

        axes[row, col].imshow(image)
        axes[row, col].set_title(category.capitalize())
        axes[row, col].axis("off")

plt.tight_layout()
plt.show()
