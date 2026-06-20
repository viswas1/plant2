import matplotlib.pyplot as plt
import matplotlib.image as mpimg

# -----------------------------
# FILE PATHS
# -----------------------------

original_img = "sample_images/test_leaf.jpg"

gradcam_img = "outputs/gradcam_overlay.png"

shap_img = "outputs/shap_explanation.png"

prediction_text = """
Pepper__bell___Bacterial_spot
Confidence: 100.00%

"""

# -----------------------------
# LOAD IMAGES
# -----------------------------

img1 = mpimg.imread(original_img)

img2 = mpimg.imread(gradcam_img)

img3 = mpimg.imread(shap_img)

# -----------------------------
# CREATE FIGURE
# -----------------------------

fig = plt.figure(
    figsize=(8,16)
)

# -----------------------------
# ORIGINAL IMAGE
# -----------------------------

ax1 = plt.subplot(4,1,1)

ax1.imshow(img1)

ax1.set_title(
    "Original Leaf Image",
    fontsize=16,
    fontweight="bold"
)

ax1.axis("off")

# -----------------------------
# PREDICTION TEXT
# -----------------------------

ax2 = plt.subplot(4,1,2)

ax2.text(
    0.5,
    0.5,
    prediction_text,
    fontsize=18,
    ha="center",
    va="center"
)

ax2.axis("off")

# -----------------------------
# GRAD-CAM
# -----------------------------

ax3 = plt.subplot(4,1,3)

ax3.imshow(img2)

ax3.set_title(
    "Grad-CAM Explanation",
    fontsize=16,
    fontweight="bold"
)

ax3.axis("off")

# -----------------------------
# SHAP
# -----------------------------

ax4 = plt.subplot(4,1,4)

ax4.imshow(img3)

ax4.set_title(
    "SHAP Explanation",
    fontsize=16,
    fontweight="bold"
)

ax4.axis("off")

# -----------------------------
# SAVE
# -----------------------------

plt.tight_layout()

plt.savefig(
    "outputs/xai_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nXAI Summary Saved")

print("outputs/xai_summary.png")