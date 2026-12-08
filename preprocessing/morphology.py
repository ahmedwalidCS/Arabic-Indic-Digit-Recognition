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

# 4. Apply Thresholding
_, binary_image = cv2.threshold(
    image_array,
    127,
    255,
    cv2.THRESH_BINARY
)

# 5. Create Kernel
kernel = np.ones((3, 3), np.uint8)

# 6. Apply Morphological Operations

erosion = cv2.erode(
    binary_image,
    kernel,
    iterations=1
)

dilation = cv2.dilate(
    binary_image,
    kernel,
    iterations=1
)

opening = cv2.morphologyEx(
    binary_image,
    cv2.MORPH_OPEN,
    kernel
)

closing = cv2.morphologyEx(
    binary_image,
    cv2.MORPH_CLOSE,
    kernel
)

# 7. Display Results
images = [
    image_array,
    binary_image,
    erosion,
    dilation,
    opening,
    closing
]

titles = [
    "Original",
    "Binary",
    "Erosion",
    "Dilation",
    "Opening",
    "Closing"
]

plt.figure(figsize=(12, 7))

for i in range(6):
    plt.subplot(2, 3, i + 1)
    plt.imshow(images[i], cmap="gray")
    plt.title(titles[i])
    plt.axis("off")

plt.suptitle(f"Digit Label: {label}")
plt.tight_layout()
plt.show()