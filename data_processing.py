
import tensorflow as tf
import os

# Dataset location
DATASET_PATH = "data/classification/classification_dataset"

# Image configuration
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

print("=" * 55)
print("AERIAL OBJECT CLASSIFICATION - DATA PREPROCESSING")
print("=" * 55)

# Load training dataset
train_dataset = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATASET_PATH, "train"),
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=True,
    seed=SEED
)

# Load validation dataset
valid_dataset = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATASET_PATH, "valid"),
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=False
)

# Load testing dataset
test_dataset = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATASET_PATH, "test"),
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=False
)

# Display class names
print("\nCLASS NAMES:")
print(train_dataset.class_names)

# Inspect one training batch
for images, labels in train_dataset.take(1):

    print("\nIMAGE INFORMATION")
    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
    print("Image data type:", images.dtype)
    print("Minimum pixel value:", tf.reduce_min(images).numpy())
    print("Maximum pixel value:", tf.reduce_max(images).numpy())

print("\nDATASET LOADING COMPLETED!")
print("=" * 55)
# --------------------------------------------------
# NORMALIZE IMAGE PIXEL VALUES
# --------------------------------------------------

normalization_layer = tf.keras.layers.Rescaling(1.0 / 255)

train_dataset = train_dataset.map(
    lambda images, labels: (normalization_layer(images), labels)
)

valid_dataset = valid_dataset.map(
    lambda images, labels: (normalization_layer(images), labels)
)

test_dataset = test_dataset.map(
    lambda images, labels: (normalization_layer(images), labels)
)

# Check normalized pixel values
for images, labels in train_dataset.take(1):
    print("\nAFTER NORMALIZATION")
    print("Minimum pixel value:", tf.reduce_min(images).numpy())
    print("Maximum pixel value:", tf.reduce_max(images).numpy())

print("\nNORMALIZATION COMPLETED!")