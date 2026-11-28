
import os
import json
import tensorflow as tf

from data_processing import train_dataset, valid_dataset

print("=" * 55)
print("AERIAL OBJECT CLASSIFICATION - MOBILENETV2")
print("=" * 55)

# Load pretrained MobileNetV2
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

# Freeze pretrained layers initially
base_model.trainable = False

# Build transfer learning model
inputs = tf.keras.Input(shape=(224, 224, 3))

# Convert pixel range from [0, 1] to [-1, 1]
x = tf.keras.layers.Rescaling(
    scale=2.0,
    offset=-1.0
)(inputs)

# Extract image features
x = base_model(x, training=False)

# Classification head
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.3)(x)

outputs = tf.keras.layers.Dense(
    1,
    activation="sigmoid"
)(x)

model = tf.keras.Model(inputs, outputs)

# Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Display architecture
model.summary()

print("\nMOBILENETV2 MODEL CREATED SUCCESSFULLY!")

# Create folders
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# Save best checkpoint
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    "models/best_mobilenetv2.keras",
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

# Early stopping
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True,
    verbose=1
)

# Reduce learning rate when progress slows
reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    min_lr=0.00001,
    verbose=1
)

# Train model
history = model.fit(
    train_dataset,
    validation_data=valid_dataset,
    epochs=10,
    callbacks=[
        checkpoint,
        early_stopping,
        reduce_lr
    ]
)

# Save final model
model.save("models/final_mobilenetv2.keras")

# Save training history for later graphs
with open("reports/mobilenetv2_history.json", "w") as file:
    json.dump(history.history, file)

print("\nMOBILENETV2 TRAINING COMPLETED!")
print("Best model: models/best_mobilenetv2.keras")
print("Final model: models/final_mobilenetv2.keras")
print("=" * 55)
