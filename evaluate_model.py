
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report
)

from data_processing import test_dataset

print("=" * 55)
print("CUSTOM CNN - MODEL EVALUATION")
print("=" * 55)

# Load the best trained model
model = tf.keras.models.load_model(
    "models/best_custom_cnn.keras"
)

# Evaluate on test dataset
test_loss, test_accuracy = model.evaluate(
    test_dataset,
    verbose=1
)

print("\nTEST RESULTS")
print("Test Loss:", round(test_loss, 4))
print("Test Accuracy:", round(test_accuracy * 100, 2), "%")

# Get actual labels
y_true = np.concatenate([
    labels.numpy().ravel()
    for images, labels in test_dataset
]).astype(int)

# Get predicted probabilities
y_prob = model.predict(test_dataset).ravel()

# Convert probabilities into class predictions
y_pred = (y_prob >= 0.5).astype(int)

# Classification report
print("\nCLASSIFICATION REPORT")

print(classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=["Bird", "Drone"],
    zero_division=0
))

# Confusion matrix
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)

print("\nCONFUSION MATRIX")
print(cm)

# Create reports directory
os.makedirs("reports", exist_ok=True)

# Visualize confusion matrix
plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=["Bird", "Drone"],
    yticklabels=["Bird", "Drone"]
)

plt.title("Custom CNN - Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()

plt.savefig(
    "reports/custom_cnn_confusion_matrix.png",
    dpi=300
)

plt.show()

print("\nEVALUATION COMPLETED!")
print("Confusion matrix saved in reports folder.")
print("=" * 55)
