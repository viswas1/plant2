import tensorflow as tf
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet import preprocess_input

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

IMG_SIZE = (224,224)

# -----------------------------------
# LOAD TEST DATA
# -----------------------------------

test_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset_split/test",
    image_size=IMG_SIZE,
    batch_size=32,
    shuffle=False
)

class_names = test_ds.class_names

test_ds = test_ds.map(
    lambda x,y: (preprocess_input(x), y)
)

# -----------------------------------
# LOAD MODEL
# -----------------------------------

model = load_model(
    "models/efficientnet_crop_disease.keras"
)

# -----------------------------------
# PREDICTIONS
# -----------------------------------

y_true = np.concatenate(
    [y.numpy() for x,y in test_ds]
)

predictions = model.predict(test_ds)

y_pred = np.argmax(
    predictions,
    axis=1
)

# -----------------------------------
# RESULTS
# -----------------------------------

acc = accuracy_score(
    y_true,
    y_pred
)

print("\nTest Accuracy:")
print(f"{acc*100:.2f}%")

print("\nClassification Report:\n")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=class_names
    )
)

print("\nConfusion Matrix:\n")

print(
    confusion_matrix(
        y_true,
        y_pred
    )
)