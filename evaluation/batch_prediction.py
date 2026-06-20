import os
import csv
import numpy as np
import tensorflow as tf

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input

# ----------------------------------
# SETTINGS
# ----------------------------------

MODEL_PATH = "models/efficientnet_crop_disease.keras"

TEST_FOLDER = "sample_images"

OUTPUT_CSV = "outputs/reports/confidence_analysis.csv"

IMG_SIZE = (224, 224)

CLASS_NAMES = [
    "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_healthy"
]

# ----------------------------------
# LOAD MODEL
# ----------------------------------

print("\nLoading Model...")

model = load_model(MODEL_PATH)

print("Model Loaded Successfully")

# ----------------------------------
# RESULTS STORAGE
# ----------------------------------

results = []

correct = 0
total = 0

# ----------------------------------
# PROCESS ALL IMAGES
# ----------------------------------

for actual_class in os.listdir(TEST_FOLDER):

    class_path = os.path.join(
        TEST_FOLDER,
        actual_class
    )

    if not os.path.isdir(class_path):
        continue

    print(f"\nProcessing {actual_class}")

    for file in os.listdir(class_path):

        if not file.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):
            continue

        img_path = os.path.join(
            class_path,
            file
        )

        # --------------------------
        # LOAD IMAGE
        # --------------------------

        img = image.load_img(
            img_path,
            target_size=IMG_SIZE
        )

        img_array = image.img_to_array(img)

        img_array = np.expand_dims(
            img_array,
            axis=0
        )

        img_array = preprocess_input(
            img_array
        )

        # --------------------------
        # PREDICTION
        # --------------------------

        prediction = model.predict(
            img_array,
            verbose=0
        )

        predicted_index = np.argmax(
            prediction
        )

        predicted_class = CLASS_NAMES[
            predicted_index
        ]

        confidence = (
            np.max(prediction) * 100
        )

        is_correct = (
            predicted_class == actual_class
        )

        if is_correct:
            correct += 1

        total += 1

        results.append([
            file,
            actual_class,
            predicted_class,
            round(confidence, 2),
            "Yes" if is_correct else "No"
        ])

        print(
            f"{file} -> "
            f"{predicted_class} "
            f"({confidence:.2f}%)"
        )

# ----------------------------------
# SAVE CSV
# ----------------------------------

with open(
    OUTPUT_CSV,
    mode="w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "Image",
        "Actual",
        "Predicted",
        "Confidence",
        "Correct"
    ])

    writer.writerows(results)

# ----------------------------------
# SUMMARY
# ----------------------------------

accuracy = (
    correct / total
) * 100

print("\n===================")
print("EXTERNAL VALIDATION")
print("===================")

print(f"Total Images : {total}")
print(f"Correct      : {correct}")
print(f"Wrong        : {total-correct}")

print(
    f"\nAccuracy = "
    f"{accuracy:.2f}%"
)

print(
    f"\nCSV Saved:\n{OUTPUT_CSV}"
)