import os
import cv2
import numpy as np
import tensorflow as tf
import matplotlib.cm as cm
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input

# ----------------------------------
# SETTINGS
# ----------------------------------

MODEL_PATH = "models/efficientnet_crop_disease.keras"

INPUT_FOLDER = "sample_images"

OUTPUT_FOLDER = "outputs/gradcam"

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

# ----------------------------------
# CREATE OUTPUT FOLDER
# ----------------------------------

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)

# ----------------------------------
# LOAD MODEL
# ----------------------------------

print("Loading Model...")

model = load_model(MODEL_PATH)

print("Model Loaded")

# ----------------------------------
# FIND LAST CONV LAYER
# ----------------------------------

last_conv_layer_name = None

for layer in reversed(model.layers):

    if len(layer.output.shape) == 4:
        last_conv_layer_name = layer.name
        break

print(
    f"Last Conv Layer: "
    f"{last_conv_layer_name}"
)

# ----------------------------------
# GRADCAM MODEL
# ----------------------------------

grad_model = tf.keras.models.Model(
    inputs=model.inputs,
    outputs=[
        model.get_layer(
            last_conv_layer_name
        ).output,
        model.output
    ]
)

# ----------------------------------
# PROCESS ALL IMAGES
# ----------------------------------

total_images = 0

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
            (".jpg",".jpeg",".png")
        ):
            continue

        img_path = os.path.join(
            class_folder,
            file
        )

        # --------------------------
        # LOAD IMAGE
        # --------------------------

        img = image.load_img(
            img_path,
            target_size=IMG_SIZE
        )

        img_array = image.img_to_array(
            img
        )

        input_img = np.expand_dims(
            img_array,
            axis=0
        )

        input_img = preprocess_input(
            input_img
        )

        # --------------------------
        # GRADCAM
        # --------------------------

        with tf.GradientTape() as tape:

            conv_outputs, predictions = (
                grad_model(input_img)
            )

            predicted_class = tf.argmax(
                predictions[0]
            )

            loss = predictions[
                :, predicted_class
            ]

        grads = tape.gradient(
            loss,
            conv_outputs
        )

        pooled_grads = tf.reduce_mean(
            grads,
            axis=(0,1,2)
        )

        conv_outputs = conv_outputs[0]

        heatmap = tf.reduce_sum(
            pooled_grads * conv_outputs,
            axis=-1
        )

        heatmap = tf.maximum(
            heatmap,
            0
        )

        heatmap = (
            heatmap /
            tf.reduce_max(heatmap)
        )

        heatmap = heatmap.numpy()

        # --------------------------
        # OVERLAY
        # --------------------------

        original_img = cv2.imread(
            img_path
        )

        original_img = cv2.resize(
            original_img,
            IMG_SIZE
        )

        heatmap_uint8 = np.uint8(
            255 * heatmap
        )

        jet = plt.get_cmap("jet")

        jet_colors = jet(
            np.arange(256)
        )[:, :3]

        jet_heatmap = jet_colors[
            heatmap_uint8
        ]

        jet_heatmap = tf.keras.utils.array_to_img(
            jet_heatmap
        )

        jet_heatmap = jet_heatmap.resize(
            (224,224)
        )

        jet_heatmap = tf.keras.utils.img_to_array(
            jet_heatmap
        )

        superimposed_img = (
            jet_heatmap * 0.4
            + original_img
        )

        superimposed_img = np.uint8(
            superimposed_img
        )

        # --------------------------
        # SAVE
        # --------------------------

        save_name = (
            f"{actual_class}_"
            f"{os.path.splitext(file)[0]}"
            "_gradcam.jpg"
        )

        save_path = os.path.join(
            OUTPUT_FOLDER,
            save_name
        )

        cv2.imwrite(
            save_path,
            cv2.cvtColor(
                superimposed_img,
                cv2.COLOR_RGB2BGR
            )
        )

        total_images += 1

        print(
            f"Saved: {save_name}"
        )

# ----------------------------------
# SUMMARY
# ----------------------------------

print("\n====================")
print("GRADCAM COMPLETE")
print("====================")

print(
    f"Images Processed: "
    f"{total_images}"
)

print(
    f"Saved To: "
    f"{OUTPUT_FOLDER}"
)