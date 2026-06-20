import pickle
import matplotlib.pyplot as plt

# -----------------------------------
# LOAD TRAINING HISTORY
# -----------------------------------

with open(
    "outputs/efficientnet_history.pkl",
    "rb"
) as f:
    history = pickle.load(f)

# -----------------------------------
# ACCURACY PLOT
# -----------------------------------

plt.figure(figsize=(8, 6))

plt.plot(
    history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("EfficientNetB0 Accuracy Curve")

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "outputs/efficientnet_accuracy_curve.png",
    dpi=300
)

plt.show()

# -----------------------------------
# LOSS PLOT
# -----------------------------------

plt.figure(figsize=(8, 6))

plt.plot(
    history["loss"],
    label="Training Loss"
)

plt.plot(
    history["val_loss"],
    label="Validation Loss"
)

plt.title("EfficientNetB0 Loss Curve")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "outputs/efficientnet_loss_curve.png",
    dpi=300
)

plt.show()

print("\nTraining Curves Saved Successfully!")