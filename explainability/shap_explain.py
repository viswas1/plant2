import tensorflow as tf
import shap
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input

# -----------------------------------
# SETTINGS
# -----------------------------------

IMG_PATH = "sample_images/test_leaf.jpg"

MODEL_PATH = "models/efficientnet_crop_disease.keras"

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

# -----------------------------------
# LOAD MODEL
# -----------------------------------

print("\nLoading Model...")

model = load_model(MODEL_PATH)

# -----------------------------------
# LOAD IMAGE
# -----------------------------------

print("Loading Image...")

img = image.load_img(
    IMG_PATH,
    target_size=IMG_SIZE
)

img_array = image.img_to_array(img)

input_img = np.expand_dims(
    img_array,
    axis=0
)

input_img = preprocess_input(input_img)

# -----------------------------------
# PREDICTION
# -----------------------------------

prediction = model.predict(input_img)

predicted_class = np.argmax(prediction)

confidence = np.max(prediction) * 100

print("\nPredicted Class Index:")
print(predicted_class)

print("\nPrediction:")
print(CLASS_NAMES[predicted_class])

print(f"Confidence: {confidence:.2f}%")

# -----------------------------------
# SHAP EXPLAINER
# -----------------------------------

print("\nCreating SHAP Explainer...")

masker = shap.maskers.Image(
    "inpaint_telea",
    input_img[0].shape
)

explainer = shap.Explainer(
    model,
    masker
)

# -----------------------------------
# COMPUTE SHAP
# -----------------------------------

print("\nComputing SHAP Values...")

shap_values = explainer(
    input_img,
    max_evals=100,  # 500
    batch_size=5     # 50
)

print("\nSHAP Object Type:")
print(type(shap_values))

print("\nSHAP Values Shape:")
print(shap_values.values.shape)

# -----------------------------------
# EXTRACT PREDICTED CLASS SHAP
# -----------------------------------

class_shap = shap_values.values[
    0, :, :, :, predicted_class
]

print("\nSelected SHAP Shape:")
print(class_shap.shape)

# -----------------------------------
# CREATE SHAP OVERLAY
# -----------------------------------

importance_map = np.mean(
    np.abs(class_shap),
    axis=2
)

importance_map = (
    importance_map - importance_map.min()
) / (
    importance_map.max() - importance_map.min() + 1e-8
)

# -----------------------------------
# PLOT
# -----------------------------------

plt.figure(figsize=(8, 8))

plt.imshow(
    img_array.astype("uint8")
)

plt.imshow(
    importance_map,
    cmap="jet",
    alpha=0.5
)

plt.title(
    f"SHAP Explanation\n{CLASS_NAMES[predicted_class]}"
)

plt.axis("off")

plt.tight_layout()

plt.savefig(
    "outputs/shap_explanation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nSHAP Explanation Saved Successfully!")
print("outputs/shap_explanation.png")