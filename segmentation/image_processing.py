import cv2
import numpy as np


def segment_image(image):

    # Convert to Grayscale
    gray_image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Apply Gaussian Blur
    blurred_image = cv2.GaussianBlur(
        gray_image,
        (5, 5),
        0
    )

    # Apply Adaptive Thresholding
    binary_image = cv2.adaptiveThreshold(
        blurred_image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        10
    )

    # Find Contours
    contours, hierarchy = cv2.findContours(
        binary_image,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Store Bounding Boxes
    digit_boxes = []

    for contour in contours:

        x, y, w, h = cv2.boundingRect(contour)

        area = cv2.contourArea(contour)

        if area > 500:

            digit_boxes.append((x, y, w, h))

    # Sort Digits from Left to Right
    digit_boxes.sort(key=lambda box: box[0])

    # Store Processed Digits
    digit_images = []

    for x, y, w, h in digit_boxes:

        digit = binary_image[y:y+h, x:x+w]

        # Find Connected Components
        num_labels, labels, stats, centroids = (
            cv2.connectedComponentsWithStats(
                digit,
                connectivity=8
            )
        )

        cleaned_digit = digit.copy()

        # Remove Small Components
        for i in range(1, num_labels):

            area = stats[i, cv2.CC_STAT_AREA]

            if area < 25:

                cleaned_digit[labels == i] = 0

        # Add Padding
        padded_digit = cv2.copyMakeBorder(
            cleaned_digit,
            10, 10, 10, 10,
            cv2.BORDER_CONSTANT,
            value=0
        )

        height, width = padded_digit.shape

        # Resize While Preserving Aspect Ratio
        target_size = 20

        scale = target_size / max(height, width)

        new_width = int(width * scale)
        new_height = int(height * scale)

        resized_digit = cv2.resize(
            padded_digit,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA
        )

        # Create 28x28 Image
        final_digit = np.zeros(
            (28, 28),
            dtype=np.uint8
        )

        x_offset = (28 - new_width) // 2
        y_offset = (28 - new_height) // 2

        final_digit[
            y_offset:y_offset + new_height,
            x_offset:x_offset + new_width
        ] = resized_digit

        digit_images.append(final_digit)

    # Draw Bounding Boxes
    result_image = image.copy()

    for x, y, w, h in digit_boxes:

        cv2.rectangle(
            result_image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            3
        )

    return digit_images, digit_boxes, result_image