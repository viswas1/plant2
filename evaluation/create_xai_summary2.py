import os
import cv2
import pandas as pd
import matplotlib.pyplot as plt

# TEST CHANGE FOR GITHUB

# -----------------------------------
# FOLDERS
# -----------------------------------

ORIGINAL_FOLDER = "sample_images"

GRADCAM_FOLDER = "outputs/gradcam"

SHAP_FOLDER = "outputs/shap"

OUTPUT_FOLDER = "outputs/xai_summary"

CSV_FILE = "outputs/reports/confidence_analysis.csv"

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)

# -----------------------------------
# LOAD CSV
# -----------------------------------

df = pd.read_csv(CSV_FILE)

print("CSV Loaded")

created = 0

# -----------------------------------
# PROCESS EACH IMAGE
# -----------------------------------

for _, row in df.iterrows():

    image_name = row["Image"]

    actual = row["Actual"]

    predicted = row["Predicted"]

    confidence = row["Confidence"]

    correct = row["Correct"]

    base_name = os.path.splitext(
        image_name
    )[0]

    # --------------------------------
    # ORIGINAL IMAGE
    # --------------------------------

    original_path = os.path.join(
        ORIGINAL_FOLDER,
        actual,
        image_name
    )

    # --------------------------------
    # GRADCAM IMAGE
    # --------------------------------

    gradcam_name = (
        f"{actual}_{base_name}_gradcam.jpg"
    )

    gradcam_path = os.path.join(
        GRADCAM_FOLDER,
        gradcam_name
    )

    # --------------------------------
    # SHAP IMAGE
    # --------------------------------

    shap_name = (
        f"{actual}_{base_name}_shap.jpg"
    )

    shap_path = os.path.join(
        SHAP_FOLDER,
        shap_name
    )

    if not (
        os.path.exists(original_path)
        and os.path.exists(gradcam_path)
        and os.path.exists(shap_path)
    ):
        print(
            f"Missing Files: {image_name}"
        )
        continue

    # --------------------------------
    # LOAD IMAGES
    # --------------------------------

    original_img = cv2.imread(
        original_path
    )

    gradcam_img = cv2.imread(
        gradcam_path
    )

    shap_img = cv2.imread(
        shap_path
    )

    original_img = cv2.cvtColor(
        original_img,
        cv2.COLOR_BGR2RGB
    )

    gradcam_img = cv2.cvtColor(
        gradcam_img,
        cv2.COLOR_BGR2RGB
    )

    shap_img = cv2.cvtColor(
        shap_img,
        cv2.COLOR_BGR2RGB
    )

    # --------------------------------
    # CREATE FIGURE
    # --------------------------------

    fig = plt.figure(
        figsize=(14,5)
    )

    plt.suptitle(
        f"Actual: {actual}\n"
        f"Predicted: {predicted}\n"
        f"Confidence: {confidence}%\n"
        f"Correct: {correct}",
        fontsize=12
    )

    # ORIGINAL

    plt.subplot(1,3,1)

    plt.imshow(original_img)

    plt.title("Original Leaf")

    plt.axis("off")

    # GRADCAM

    plt.subplot(1,3,2)

    plt.imshow(gradcam_img)

    plt.title("Grad-CAM")

    plt.axis("off")

    # SHAP

    plt.subplot(1,3,3)

    plt.imshow(shap_img)

    plt.title("SHAP")

    plt.axis("off")

    plt.tight_layout()

    # --------------------------------
    # SAVE
    # --------------------------------

    save_name = (
        f"{actual}_{base_name}_summary.jpg"
    )

    save_path = os.path.join(
        OUTPUT_FOLDER,
        save_name
    )

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    created += 1

    print(
        f"Saved: {save_name}"
    )

# -----------------------------------
# SUMMARY
# -----------------------------------

print("\n======================")
print("XAI SUMMARY COMPLETE")
print("======================")

print(
    f"Figures Created: {created}"
)

print(
    f"Saved To: {OUTPUT_FOLDER}"
)