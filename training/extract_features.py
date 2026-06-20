import numpy as np
import tensorflow as tf

from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D

IMG_SIZE = (224,224)
BATCH_SIZE = 32

# Dataset

train_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset_split/train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset_split/validation",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset_split/test",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# CNN Feature Extractor

base_model = EfficientNetB0(
    weights='imagenet',
    include_top=False,
    input_shape=(224,224,3)
)

x = GlobalAveragePooling2D()(base_model.output)

feature_extractor = Model(
    inputs=base_model.input,
    outputs=x
)

# Preprocessing

def preprocess(ds):

    ds = ds.map(
        lambda x,y: (preprocess_input(x), y)
    )

    return ds

train_ds = preprocess(train_ds)
val_ds = preprocess(val_ds)
test_ds = preprocess(test_ds)

# Extract Features

print("Extracting Train Features...")

X_train = feature_extractor.predict(train_ds)

y_train = np.concatenate(
    [y.numpy() for _,y in train_ds]
)

print("Extracting Validation Features...")

X_val = feature_extractor.predict(val_ds)

y_val = np.concatenate(
    [y.numpy() for _,y in val_ds]
)

print("Extracting Test Features...")

X_test = feature_extractor.predict(test_ds)

y_test = np.concatenate(
    [y.numpy() for _,y in test_ds]
)

# Save

np.save("features_train.npy", X_train)
np.save("labels_train.npy", y_train)

np.save("features_val.npy", X_val)
np.save("labels_val.npy", y_val)

np.save("features_test.npy", X_test)
np.save("labels_test.npy", y_test)

print("\nFeature Extraction Complete")
print("Train Shape:", X_train.shape)
print("Validation Shape:", X_val.shape)
print("Test Shape:", X_test.shape)