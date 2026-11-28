
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from data_processing import test_dataset

print("=" * 55)
print("MOBILENETV2 MODEL EVALUATION")
print("=" * 55)

# Load the best trained MobileNetV2 model
model = tf.keras.models.load_model(
    "models/best_mobilenetv2.keras"
)

print("\nBest MobileNetV2 model loaded successfully!")

# Evaluate model on test dataset
test_loss, test_accuracy = model.evaluate(
    test_dataset,
    verbose=1
)

print("\nTEST RESULTS")
print("-" * 40)
print(f"Test Loss     : {test_loss:.4f}")
print(f"Test Accuracy : {test_accuracy * 100:.2f}%")

# Get actual labels
y_true = np.concatenate([
    labels.numpy().reshape(-1)
    for images, labels in test_dataset
])

# Generate predictions
predictions = model.predict(test_dataset)

# Convert probabilities into class labels
y_pred = (predictions.reshape(-1) >= 0.5).astype(int)

# Class names: 0 = Bird, 1 = Drone
class_names = ["Bird", "Drone"]

# Classification report
print("\nCLASSIFICATION REPORT")
print("-" * 55)

report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=class_names,
    digits=4
)

print(report)

# Confusion matrix
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)

print("CONFUSION MATRIX")
print(cm)

# Create reports folder
os.makedirs("reports", exist_ok=True)

# Save classification report
with open(
    "reports/mobilenetv2_classification_report.txt",
    "w"
) as file:
    file.write(f"Test Loss: {test_loss:.4f}\n")
    file.write(f"Test Accuracy: {test_accuracy * 100:.2f}%\n\n")
    file.write(report)
    file.write("\nConfusion Matrix:\n")
    file.write(str(cm))

# Plot confusion matrix
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

disp.plot(
    cmap="Greens",
    values_format="d"
)

plt.title("MobileNetV2 - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    "reports/mobilenetv2_confusion_matrix.png",
    dpi=300
)

plt.show()

print("\nEvaluation report saved successfully!")
print("Confusion matrix saved successfully!")

print("\nMOBILENETV2 EVALUATION COMPLETED!")
print("=" * 55)
