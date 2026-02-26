import tensorflow as tf
import numpy as np
import sys
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import os

MODEL_PATH = "models/brain_model.h5"

# ==========================
# CHECK IMAGE PATH FROM USER
# ==========================
if len(sys.argv) < 2:
    print("❌ Please provide image path")
    print("Usage: python predict.py path_to_image")
    sys.exit()

IMG_PATH = sys.argv[1]

if not os.path.exists(IMG_PATH):
    print("❌ Image path not found")
    sys.exit()

# ==========================
# LOAD MODEL
# ==========================
model = tf.keras.models.load_model(MODEL_PATH)

# ==========================
# LOAD & PREPROCESS IMAGE
# ==========================
img = image.load_img(IMG_PATH, target_size=(160,160))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)

# MobileNetV2 preprocessing
img_array = preprocess_input(img_array)

# ==========================
# PREDICT
# ==========================
prediction = model.predict(img_array)
confidence = prediction[0][0]

print("\nPrediction Result:")
print("-------------------")

if confidence > 0.5:
    print(f"🧠 Tumor Detected")
    print(f"Confidence: {confidence*100:.2f}%")
else:
    print(f"✅ No Tumor")
    print(f"Confidence: {(1-confidence)*100:.2f}%")