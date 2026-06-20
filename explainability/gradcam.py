import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input

# =====================================
# SETTINGS
# =====================================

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

# =====================================
# LOAD MODEL
# =====================================

model = load_model(MODEL_PATH)

# =====================================
# FIND LAST CONV LAYER
# =====================================

last_conv_layer_name = "top_conv"

print("\nLast Conv Layer:", last_conv_layer_name)

# =====================================
# LOAD IMAGE
# =====================================

img = image.load_img(
    IMG_PATH,
    target_size=IMG_SIZE
)

img_array = image.img_to_array(img)

original_img = img_array.astype("uint8")

input_img = np.expand_dims(
    img_array,
    axis=0
)

input_img = preprocess_input(input_img)

# =====================================
# GRADCAM MODEL
# =====================================

grad_model = tf.keras.models.Model(
    inputs=model.inputs,
    outputs=[
        model.get_layer(last_conv_layer_name).output,
        model.output
    ]
)

# =====================================
# COMPUTE HEATMAP
# =====================================

with tf.GradientTape() as tape:

    conv_outputs, predictions = grad_model(input_img)

    predicted_class = tf.argmax(
        predictions[0]
    )

    loss = predictions[:, predicted_class]

grads = tape.gradient(
    loss,
    conv_outputs
)

pooled_grads = tf.reduce_mean(
    grads,
    axis=(0, 1, 2)
)

conv_outputs = conv_outputs[0]

heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]

heatmap = tf.squeeze(heatmap)

heatmap = np.maximum(
    heatmap,
    0
)

heatmap /= np.max(heatmap)



# =====================================
# SAVE HEATMAP
# =====================================

plt.matshow(
    heatmap,
    cmap="jet"
)

plt.colorbar()

plt.title("Grad-CAM Heatmap")

plt.savefig(
    "outputs/gradcam_heatmap.png",
    dpi=300
)

# =====================================
# OVERLAY
# =====================================

heatmap_resized = cv2.resize(
    heatmap,
    (original_img.shape[1],
     original_img.shape[0])
)

heatmap_uint8 = np.uint8(
    255 * heatmap_resized
)

heatmap_color = cv2.applyColorMap(
    heatmap_uint8,
    cv2.COLORMAP_JET
)

overlay = cv2.addWeighted(
    original_img,
    0.6,
    heatmap_color,
    0.4,
    0
)

cv2.imwrite(
    "outputs/gradcam_overlay.png",
    cv2.cvtColor(
        overlay,
        cv2.COLOR_RGB2BGR
    )
)

# =====================================
# RESULT
# =====================================

predicted_class_name = CLASS_NAMES[
    predicted_class.numpy()
]

confidence = np.max(
    predictions.numpy()
) * 100

print("\nPrediction:")
print(predicted_class_name)

print(
    f"Confidence: {confidence:.2f}%"
)

print(
    "\nSaved:"
)

print(
    "outputs/gradcam_heatmap.png"
)

print(
    "outputs/gradcam_overlay.png"
)