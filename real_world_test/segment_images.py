import cv2
import numpy as np
import os

# Image path
image_path = "real_world_test/images/handwritten_digits.jpg"

# Results folder
output_folder = "real_world_test/results"
os.makedirs(output_folder, exist_ok=True)

# Read image
image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError("Image not found!")

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Reduce noise
blur = cv2.GaussianBlur(gray, (5, 5), 0)

# Convert to binary image
binary = cv2.adaptiveThreshold(
    blur,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY_INV,
    31,
    12
)

# Detect rows using horizontal projection
row_projection = np.sum(binary > 0, axis=1)

active_rows = np.where(row_projection > 10)[0]

# Group consecutive rows
rows = []

if len(active_rows) > 0:

    start = active_rows[0]
    previous = active_rows[0]

    for current in active_rows[1:]:

        if current > previous + 1:
            rows.append((start, previous))

            start = current

        previous = current

    rows.append((start, previous))


digit_count = 0

# Process each row
for row_number, (y1, y2) in enumerate(rows, start=1):

    row_image = binary[y1:y2 + 1, :]

    # Detect connected components
    number_of_labels, labels, stats, centers = (
        cv2.connectedComponentsWithStats(
            row_image,
            connectivity=8
        )
    )

    digits = []

    for i in range(1, number_of_labels):

        x, y, w, h, area = stats[i]

        # Remove tiny noise
        if area >= 100:

            digits.append((x, y, w, h))

    # Sort digits from left to right
    digits.sort(key=lambda box: box[0])

    print(f"Row {row_number}: {len(digits)} digits detected")

    # Process each digit
    for digit_number, (x, y, w, h) in enumerate(digits, start=1):

        digit = row_image[y:y+h, x:x+w]

        # Add padding
        digit = cv2.copyMakeBorder(
            digit,
            5, 5, 5, 5,
            cv2.BORDER_CONSTANT,
            value=0
        )

        # Resize while preserving aspect ratio
        height, width = digit.shape

        scale = 20 / max(height, width)

        new_width = int(width * scale)
        new_height = int(height * scale)

        resized = cv2.resize(
            digit,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA
        )

        # Create 28x28 image
        final_image = np.zeros((28, 28), dtype=np.uint8)

        x_offset = (28 - new_width) // 2
        y_offset = (28 - new_height) // 2

        final_image[
            y_offset:y_offset + new_height,
            x_offset:x_offset + new_width
        ] = resized

        digit_count += 1

        filename = f"row{row_number}_digit{digit_number}.png"

        cv2.imwrite(
            os.path.join(output_folder, filename),
            final_image
        )


print("\nTotal Detected Digits:", digit_count)
print("Segmentation Completed!")