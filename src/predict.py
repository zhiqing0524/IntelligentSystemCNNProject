import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import tkinter as tk
from tkinter import filedialog, messagebox
import matplotlib.pyplot as plt

# ----------- Configuration ----------- #
MODEL_PATH = '../models/waste_cnn_model.keras'
IMG_SIZE = (128, 128)

# Class labels (match your dataset exactly)
class_labels = [
    'aerosol_cans', 'aluminum_food_cans', 'aluminum_soda_cans', 'cardboard_boxes',
    'cardboard_packaging', 'clothing', 'coffee_grounds', 'disposable_plastic_cutlery',
    'eggshells', 'food_waste', 'glass_beverage_bottles', 'glass_cosmetic_containers',
    'glass_food_jars', 'magazines', 'newspaper', 'office_paper', 'paper_cups',
    'plastic_cup_lids', 'plastic_detergent_bottles', 'plastic_food_containers',
    'plastic_shopping_bags', 'plastic_soda_bottles', 'plastic_straws',
    'plastic_trash_bags', 'plastic_water_bottles', 'shoes', 'steel_food_cans',
    'styrofoam_cups', 'styrofoam_food_containers', 'tea_bags'
]

# ----------- Load the model ----------- #
print("Loading model...")
try:
    model = load_model(MODEL_PATH)
except Exception as e:
    print(f"❌ Failed to load model: {e}")
    exit(1)
print("✅ Model loaded successfully.")

# ----------- Open File Dialog ----------- #
def choose_file():
    root = tk.Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(
        title='Select an image to classify',
        filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp")]
    )
    return file_path

file_path = choose_file()

if not file_path or not os.path.isfile(file_path):
    print("❌ No valid file selected.")
    exit(0)

# ----------- Preprocess and Predict ----------- #
try:
    img = image.load_img(file_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    predictions = model.predict(img_array)
    predicted_class_idx = np.argmax(predictions[0])
    confidence = np.max(predictions[0])
    predicted_class = class_labels[predicted_class_idx]

    # ----------- Show Results ----------- #
    print("\n🔍 Prediction Results:")
    print(f"📂 File: {os.path.basename(file_path)}")
    print(f"🏷️  Predicted Class: {predicted_class}")
    print(f"📊 Confidence: {confidence:.2%}")

    # 🔝 Top-3 Predictions
    print("\n🔝 Top-3 Predictions:")
    top_indices = predictions[0].argsort()[-3:][::-1]
    for i in top_indices:
        print(f"{class_labels[i]}: {predictions[0][i]:.2%}")

    # Optional: Display Image with Prediction
    plt.imshow(img)
    plt.title(f"Prediction: {predicted_class} ({confidence:.2%})")
    plt.axis('off')
    plt.show()

except Exception as e:
    print(f"❌ Error during prediction: {e}")
