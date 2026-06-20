import tensorflow as tf
import pickle

from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.layers import (
    GlobalAveragePooling2D,
    Dense,
    Dropout
)
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint
)

# =====================================
# CONFIGURATION
# =====================================

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15

# =====================================
# LOAD DATASETS
# =====================================

train_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset_split/train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset_split/validation",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = train_ds.class_names

print("\nClasses Found:")
print(class_names)

# =====================================
# PREPROCESSING
# =====================================

train_ds = train_ds.map(
    lambda x, y: (preprocess_input(x), y)
)

val_ds = val_ds.map(
    lambda x, y: (preprocess_input(x), y)
)

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

# =====================================
# CLASS WEIGHTS
# =====================================
# Replace with your actual values if different

class_weights = {
    0: 1.18,
    1: 0.79,
    2: 1.17,
    3: 1.17,
    4: 7.82,
    5: 1.17,
    6: 0.62,
    7: 1.25,
    8: 0.67,
    9: 0.75
}

# =====================================
# EFFICIENTNETB0 MODEL
# =====================================

base_model = EfficientNetB0(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False

# Classification Head

x = base_model.output

x = GlobalAveragePooling2D()(x)

x = Dropout(0.3)(x)

x = Dense(
    256,
    activation="relu"
)(x)

x = Dropout(0.3)(x)

outputs = Dense(
    10,
    activation="softmax"
)(x)

model = Model(
    inputs=base_model.input,
    outputs=outputs
)

# =====================================
# COMPILE MODEL
# =====================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =====================================
# CALLBACKS
# =====================================

checkpoint = ModelCheckpoint(
    filepath="models/efficientnet_crop_disease.keras",
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
    verbose=1
)

# =====================================
# TRAIN MODEL
# =====================================

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=[
        checkpoint,
        early_stop
    ]
)

# =====================================
# SAVE TRAINING HISTORY
# =====================================

with open(
    "outputs/efficientnet_history.pkl",
    "wb"
) as f:
    pickle.dump(history.history, f)

print("\nTraining Completed Successfully!")

# =====================================
# SAVE FINAL MODEL
# =====================================

model.save(
    "models/efficientnet_crop_disease_final.keras"
)

print("\nModel Saved Successfully!")