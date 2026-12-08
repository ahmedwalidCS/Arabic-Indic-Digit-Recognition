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

# 5. Find Contours
contours, hierarchy = cv2.findContours(
    binary_image,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

# 6. Create a Copy of the Original Image
contour_image = cv2.cvtColor(image_array, cv2.COLOR_GRAY2BGR)

# 7. Extract Bounding Box and Crop Digit
for contour in contours:

    x, y, w, h = cv2.boundingRect(contour)

    print("X:", x)
    print("Y:", y)
    print("Width:", w)
    print("Height:", h)

    # Draw Bounding Box
    cv2.rectangle(
        contour_image,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        1
    )

    # Crop Digit
    digit = image_array[y:y+h, x:x+w]

# 8. Resize While Preserving Aspect Ratio

target_size = 20

scale = target_size / max(h, w)

new_width = int(w * scale)
new_height = int(h * scale)

resized_digit = cv2.resize(
    digit,
    (new_width, new_height),
    interpolation=cv2.INTER_AREA
)

# 9. Apply Padding

final_image = np.zeros((28, 28), dtype=np.uint8)

x_offset = (28 - new_width) // 2
y_offset = (28 - new_height) // 2

final_image[
    y_offset:y_offset + new_height,
    x_offset:x_offset + new_width
] = resized_digit

# 10. Display Results

plt.figure(figsize=(12, 5))

plt.subplot(1, 3, 1)
plt.imshow(digit, cmap="gray")
plt.title("Cropped Digit")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(resized_digit, cmap="gray")
plt.title("Resized Digit")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(final_image, cmap="gray")
plt.title("Final Image 28x28")
plt.axis("off")

plt.show()

# 11. Print Image Shapes

print("Cropped Shape:", digit.shape)
print("Resized Shape:", resized_digit.shape)
print("Final Shape:", final_image.shape)

# 12. Apply Normalization
normalized_image = final_image.astype(np.float32) / 255.0

# 13. Print Information
print("Original Data Type:", final_image.dtype)
print("Normalized Data Type:", normalized_image.dtype)

print("Original Min:", final_image.min())
print("Original Max:", final_image.max())

print("Normalized Min:", normalized_image.min())
print("Normalized Max:", normalized_image.max())