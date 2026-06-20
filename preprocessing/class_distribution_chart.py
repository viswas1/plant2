import matplotlib.pyplot as plt

classes = [
    "Pepper_Bacterial_Spot",
    "Pepper_Healthy",
    "Potato_Early_Blight",
    "Potato_Late_Blight",
    "Potato_Healthy",
    "Tomato_Early_Blight",
    "Tomato_Late_Blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria",
    "Tomato_Healthy"
]

counts = [
    697,
    1034,
    700,
    700,
    106,
    700,
    1336,
    666,
    1239,
    1113
]

plt.figure(figsize=(12, 6))

bars = plt.bar(classes, counts)

plt.title("Class Distribution of Crop Disease Dataset")
plt.xlabel("Classes")
plt.ylabel("Number of Images")

plt.xticks(rotation=45, ha='right')

# Display count above each bar
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width()/2,
        height + 10,
        str(height),
        ha='center'
    )

plt.tight_layout()

# Save figure
plt.savefig("outputs/class_distribution.png", dpi=300)

plt.show()