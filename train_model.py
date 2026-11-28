
import os
import tensorflow as tf

# Import prepared datasets
from data_processing import train_dataset, valid_dataset

# Import our improved CNN
from custom_cnn import model

print("=" * 55)
print("AERIAL OBJECT CLASSIFICATION - MODEL TRAINING")
print("=" * 55)

# Create model directory
os.makedirs("models", exist_ok=True)

# Save the best model
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath="models/best_custom_cnn.keras",
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

# Stop training if validation loss does not improve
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

# Train the CNN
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

# Save final training model
model.save("models/final_custom_cnn.keras")

print("\nMODEL TRAINING COMPLETED!")
print("Best model: models/best_custom_cnn.keras")
print("Final model: models/final_custom_cnn.keras")
print("=" * 55)
