import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import os

# ======================
# SETTINGS
# ======================
DATA_DIR = "dataset"
IMG_SIZE = (160, 160)
BATCH_SIZE = 32
EPOCHS = 5

# ======================
# LOAD DATA
# ======================
train_dataset = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_dataset = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_dataset.class_names
print("Classes:", class_names)

AUTOTUNE = tf.data.AUTOTUNE

# Apply preprocessing for MobileNetV2
train_dataset = train_dataset.map(
    lambda x, y: (preprocess_input(x), y)
).prefetch(buffer_size=AUTOTUNE)

val_dataset = val_dataset.map(
    lambda x, y: (preprocess_input(x), y)
).prefetch(buffer_size=AUTOTUNE)

# ======================
# BASE MODEL
# ======================
base_model = MobileNetV2(
    input_shape=(160,160,3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

# ======================
# BUILD MODEL
# ======================
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.4),
    layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# ======================
# TRAIN
# ======================
history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS
)

# ======================
# SAVE MODEL
# ======================
os.makedirs("models", exist_ok=True)
model.save("models/brain_model.h5")

print("✅ Model Saved Successfully in models/brain_model.h5")