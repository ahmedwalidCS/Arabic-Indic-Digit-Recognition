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


# 4. Display Image Information
print("Label:", label)

print("Image Shape:", image_array.shape)

print("Data Type:", image_array.dtype)

print("Minimum Pixel Value:", image_array.min())

print("Maximum Pixel Value:", image_array.max())


# 5. Display Original Image
plt.figure(figsize=(5, 5))

plt.imshow(image_array, cmap="gray")

plt.title(f"Digit Label: {label}")

plt.axis("off")

plt.show()


# 6. Display Pixel Values
print("\nPixel Matrix:")

print(image_array)


# 7. Read Image Using OpenCV
print("\nOpenCV Image Shape:")

print(image_array.shape)
