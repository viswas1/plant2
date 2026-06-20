import numpy as np
import joblib

from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# Load Features

X_train = np.load("features_train.npy")
y_train = np.load("labels_train.npy")

X_val = np.load("features_val.npy")
y_val = np.load("labels_val.npy")

print("Training SVM...")

svm = SVC(
    kernel='linear',
    C=1,
    class_weight='balanced',
    probability=True
)

svm.fit(X_train, y_train)

print("Validation Prediction...")

y_pred = svm.predict(X_val)

accuracy = accuracy_score(y_val, y_pred)

print(f"\nValidation Accuracy: {accuracy*100:.2f}%")

joblib.dump(
    svm,
    "cnn_svm_model.pkl"
)

print("\nModel Saved")