import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.metrics import confusion_matrix

X_test = np.load("features_test.npy")
y_test = np.load("labels_test.npy")

model = joblib.load("cnn_svm_model.pkl")

y_pred = model.predict(X_test)

cm = confusion_matrix(y_test, y_pred)

classes = [
    "Pep_Bac",
    "Pep_H",
    "Pot_EB",
    "Pot_LB",
    "Pot_H",
    "Tom_EB",
    "Tom_LB",
    "Tom_LM",
    "Tom_Sept",
    "Tom_H"
]

plt.figure(figsize=(10,8))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=classes,
    yticklabels=classes
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("CNN-SVM Confusion Matrix")

plt.tight_layout()

plt.savefig(
    "outputs/confusion_matrix.png",
    dpi=300
)

plt.show()