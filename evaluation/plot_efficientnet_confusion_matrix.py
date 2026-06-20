import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet import preprocess_input

from sklearn.metrics import confusion_matrix

# ------------------------------------
# LOAD TEST DATA
# ------------------------------------

IMG_SIZE = (224, 224)

test_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset_split/test",
    image_size=IMG_SIZE,
    batch_size=32,
    shuffle=False
)

class_names = test_ds.class_names

test_ds = test_ds.map(
    lambda x, y: (preprocess_input(x), y)
)

# ------------------------------------
# LOAD MODEL
# ------------------------------------

model = load_model(
    "models/efficientnet_crop_disease.keras"
)

# ------------------------------------
# PREDICTIONS
# ------------------------------------

y_true = np.concatenate(
    [y.numpy() for x, y in test_ds]
)

predictions = model.predict(test_ds)

y_pred = np.argmax(
    predictions,
    axis=1
)

# ------------------------------------
# CONFUSION MATRIX
# ------------------------------------

cm = confusion_matrix(
    y_true,
    y_pred
)

# ------------------------------------
# PLOT
# ------------------------------------

plt.figure(figsize=(12, 10))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("EfficientNetB0 Confusion Matrix")

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.xticks(rotation=90)
plt.yticks(rotation=0)

plt.tight_layout()

plt.savefig(
    "outputs/efficientnet_confusion_matrix.png",
    dpi=300
)

plt.show()

print("\nConfusion Matrix Saved Successfully!")