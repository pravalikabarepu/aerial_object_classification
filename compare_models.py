
import os
import pandas as pd
import matplotlib.pyplot as plt

# Create reports folder if it does not exist
os.makedirs("reports", exist_ok=True)

print("=" * 55)
print("CUSTOM CNN VS MOBILENETV2 - MODEL COMPARISON")
print("=" * 55)

# Model evaluation results
results = {
    "Model": ["Custom CNN", "MobileNetV2"],
    "Test Accuracy": [80.47, 96.74],
    "Test Loss": [0.4439, 0.0543],
    "Correct Predictions": [173, 208],
    "Incorrect Predictions": [42, 7]
}

# Convert results into a DataFrame
df = pd.DataFrame(results)

print("\nMODEL COMPARISON TABLE")
print("-" * 55)
print(df.to_string(index=False))

# Save comparison table
df.to_csv("reports/model_comparison.csv", index=False)

# -----------------------------------------
# Graph 1: Test Accuracy Comparison
# -----------------------------------------

plt.figure(figsize=(8, 5))

bars = plt.bar(
    df["Model"],
    df["Test Accuracy"]
)

plt.title("Test Accuracy Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 105)

for bar, value in zip(bars, df["Test Accuracy"]):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{value:.2f}%",
        ha="center"
    )

plt.tight_layout()
plt.savefig("reports/model_accuracy_comparison.png")
plt.show()

# -----------------------------------------
# Graph 2: Test Loss Comparison
# -----------------------------------------

plt.figure(figsize=(8, 5))

bars = plt.bar(
    df["Model"],
    df["Test Loss"]
)

plt.title("Test Loss Comparison")
plt.xlabel("Models")
plt.ylabel("Test Loss")

for bar, value in zip(bars, df["Test Loss"]):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.01,
        f"{value:.4f}",
        ha="center"
    )

plt.tight_layout()
plt.savefig("reports/model_loss_comparison.png")
plt.show()

# -----------------------------------------
# Graph 3: Correct vs Incorrect Predictions
# -----------------------------------------

plt.figure(figsize=(8, 5))

x = range(len(df))
width = 0.35

plt.bar(
    [i - width / 2 for i in x],
    df["Correct Predictions"],
    width,
    label="Correct"
)

plt.bar(
    [i + width / 2 for i in x],
    df["Incorrect Predictions"],
    width,
    label="Incorrect"
)

plt.xticks(list(x), df["Model"])
plt.title("Correct vs Incorrect Predictions")
plt.xlabel("Models")
plt.ylabel("Number of Images")
plt.legend()

plt.tight_layout()
plt.savefig("reports/prediction_comparison.png")
plt.show()

print("\nCOMPARISON COMPLETED SUCCESSFULLY!")
print("\nFiles saved:")
print("1. reports/model_comparison.csv")
print("2. reports/model_accuracy_comparison.png")
print("3. reports/model_loss_comparison.png")
print("4. reports/prediction_comparison.png")

print("\nBEST MODEL: MobileNetV2")
print("Test Accuracy: 96.74%")
print("=" * 55)
