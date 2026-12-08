from datasets import load_dataset
import numpy as np
import matplotlib.pyplot as plt
import cv2

# 1. Load Dataset
dataset = load_dataset("MagedSaeed/MADBase")
train_data = dataset["train"]

# 2. Get One Image
sample = train_data[0]

image = sample["image"]
label = sample["label"]

# 3. Convert Image to NumPy Array
image_array = np.array(image)

# 4. Global Thresholding
_, global_image = cv2.threshold(
    image_array,
    127,
    255,
    cv2.THRESH_BINARY
)

# 5. Adaptive Thresholding
adaptive_image = cv2.adaptiveThreshold(
    image_array,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    11,
    2
)

# 6. Display Three Images
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(image_array, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(global_image, cmap="gray")
plt.title("Global Thresholding")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(adaptive_image, cmap="gray")
plt.title("Adaptive Thresholding")
plt.axis("off")

plt.suptitle(f"Digit Label: {label}")
plt.show()

# 7. Display Unique Pixel Values
print("Original:", np.unique(image_array))
print("Global:", np.unique(global_image))
print("Adaptive:", np.unique(adaptive_image))