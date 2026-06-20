import os
import shap
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input

# -----------------------------------
# SETTINGS
# -----------------------------------

MODEL_PATH = "models/efficientnet_crop_disease.keras"

INPUT_FOLDER = "sample_images"

OUTPUT_FOLDER = "outputs/shap"

IMG_SIZE = (224,224)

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

# -----------------------------------
# CREATE OUTPUT FOLDER
# -----------------------------------

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)

# -----------------------------------
# LOAD MODEL
# -----------------------------------

print("\nLoading Model...")

model = load_model(MODEL_PATH)

print("Model Loaded Successfully")

# -----------------------------------
# PROCESS COUNTER
# -----------------------------------

processed = 0

# -----------------------------------
# LOOP THROUGH ALL IMAGES
# -----------------------------------

for actual_class in os.listdir(INPUT_FOLDER):

    class_folder = os.path.join(
        INPUT_FOLDER,
        actual_class
    )

    if not os.path.isdir(class_folder):
        continue

    print(f"\nProcessing {actual_class}")

    for file in os.listdir(class_folder):

        if not file.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):
            continue

        img_path = os.path.join(
            class_folder,
            file
        )

        try:

            # -------------------------
            # LOAD IMAGE
            # -------------------------

            img = image.load_img(
                img_path,
                target_size=IMG_SIZE
            )

            img_array = image.img_to_array(img)

            original_img = img_array.astype(
                np.uint8
            )

            input_img = np.expand_dims(
                img_array,
                axis=0
            )

            input_img = preprocess_input(
                input_img
            )

            # -------------------------
            # PREDICTION
            # -------------------------

            prediction = model.predict(
                input_img,
                verbose=0
            )

            predicted_class = np.argmax(
                prediction
            )

            confidence = (
                np.max(prediction) * 100
            )

            # -------------------------
            # SHAP
            # -------------------------

            masker = shap.maskers.Image(
                "blur(32,32)",
                input_img[0].shape
            )

            explainer = shap.Explainer(
                model,
                masker
            )

            shap_values = explainer(
                input_img,
                max_evals=50,
                batch_size=1
            )

            # -------------------------
            # EXTRACT PREDICTED CLASS
            # -------------------------

            class_shap = shap_values.values[
                0, :, :, :, predicted_class
            ]

            importance_map = np.mean(
                np.abs(class_shap),
                axis=-1
            )

            # -------------------------
            # SAVE FIGURE
            # -------------------------

            plt.figure(
                figsize=(8,4)
            )

            plt.subplot(1,2,1)

            plt.imshow(
                original_img.astype(np.uint8)
            )

            plt.title("Original")

            plt.axis("off")

            plt.subplot(1,2,2)

            plt.imshow(
                importance_map,
                cmap="jet"
            )

            plt.title(
                f"SHAP\n"
                f"{CLASS_NAMES[predicted_class]}\n"
                f"{confidence:.2f}%"
            )

            plt.axis("off")

            save_name = (
                f"{actual_class}_"
                f"{os.path.splitext(file)[0]}"
                "_shap.jpg"
            )

            save_path = os.path.join(
                OUTPUT_FOLDER,
                save_name
            )

            plt.tight_layout()

            plt.savefig(
                save_path,
                dpi=300,
                bbox_inches="tight"
            )

            plt.close()

            processed += 1

            print(
                f"Saved: {save_name}"
            )

            # --------------------------------
            # FREE MEMORY
            # --------------------------------

            del shap_values
            del explainer

        except Exception as e:

            print(
                f"\nFailed: {file}"
            )

            print(e)

# -----------------------------------
# SUMMARY
# -----------------------------------

print("\n====================")
print("SHAP COMPLETE")
print("====================")

print(
    f"Images Processed: "
    f"{processed}"
)

print(
    f"Saved To: "
    f"{OUTPUT_FOLDER}"
)