# =====================================
# Arabic Indic Digit Recognition
# Dataset Inspection
# =====================================

from datasets import load_dataset
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter


# 1. Load Dataset
print("Loading MADBase Dataset...")

dataset = load_dataset("MagedSaeed/MADBase")

print("\nDataset Loaded Successfully!")


# 2. Display Dataset Information
print("\n========== DATASET INFORMATION ==========")

print(dataset)

print("\nAvailable Splits:")
print(dataset.keys())


# 3. Get Training and Testing Data
train_data = dataset["train"]
test_data = dataset["test"]

print("\n========== DATASET SIZE ==========")

print("Training Images:", len(train_data))
print("Testing Images:", len(test_data))


# 4. Display Dataset Features
print("\n========== DATASET FEATURES ==========")

print(train_data.features)


# 5. Count Images in Each Class
labels = train_data["label"]

class_counts = Counter(labels)

print("\n========== CLASS DISTRIBUTION ==========")

for digit in range(10):

    print(
        f"Digit {digit}: {class_counts[digit]} images"
    )


# 6. Inspect One Image
sample = train_data[0]

image = sample["image"]
label = sample["label"]

print("\n========== IMAGE INFORMATION ==========")

print("Label:", label)
print("Image Size:", image.size)
print("Image Mode:", image.mode)


# 7. Display Sample Images
fig, axes = plt.subplots(2, 5, figsize=(12, 6))

for digit in range(10):

    digit_samples = [
        i for i, label in enumerate(labels)
        if label == digit
    ]

    sample_index = digit_samples[0]

    sample = train_data[sample_index]

    axes[digit // 5, digit % 5].imshow(
        sample["image"],
        cmap="gray"
    )

    axes[digit // 5, digit % 5].set_title(
        f"Label: {digit}"
    )

    axes[digit // 5, digit % 5].axis("off")


plt.tight_layout()
plt.show()
