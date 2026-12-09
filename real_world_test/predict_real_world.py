import os
import cv2
import torch
import numpy as np

from PIL import Image

from models.custom_cnn import CustomCNN
from models.mobilenetv2 import MobileNetV2
from training.mobilenet_dataset import mobilenet_transform


# Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# Load Custom CNN
custom_model = CustomCNN().to(device)

custom_model.load_state_dict(
    torch.load(
        "models/custom_cnn.pth",
        map_location=device,
        weights_only=True
    )
)


# Load MobileNetV2
mobilenet_model = MobileNetV2().to(device)

mobilenet_model.load_state_dict(
    torch.load(
        "models/mobilenetv2.pth",
        map_location=device,
        weights_only=True
    )
)


custom_model.eval()
mobilenet_model.eval()


# Images folder
images_folder = "real_world_test/results"


# Expected digits from left to right
expected_digits = [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]


custom_correct = 0
mobilenet_correct = 0

total = 0


# Test images
with torch.inference_mode():

    for row_number in range(2, 5):

        for digit_number in range(1, 11):

            filename = (
                f"row{row_number}_digit{digit_number}.png"
            )

            image_path = os.path.join(
                images_folder,
                filename
            )

            # Read image
            image = cv2.imread(
                image_path,
                cv2.IMREAD_GRAYSCALE
            )

            if image is None:
                print("Image not found:", filename)
                continue

            # Ground Truth
            true_digit = expected_digits[digit_number - 1]

            # Custom CNN preprocessing
            custom_tensor = torch.tensor(
                image,
                dtype=torch.float32
            )

            custom_tensor = custom_tensor.unsqueeze(0)
            custom_tensor = custom_tensor.unsqueeze(0)

            custom_tensor = custom_tensor / 255.0

            custom_tensor = custom_tensor.to(device)

            # Custom CNN prediction
            custom_output = custom_model(custom_tensor)

            custom_prediction = custom_output.argmax(
                dim=1
            ).item()

            custom_confidence = torch.softmax(
                custom_output,
                dim=1
            ).max().item() * 100

            # MobileNetV2 preprocessing
            pil_image = Image.fromarray(image)

            mobilenet_tensor = mobilenet_transform(
                pil_image
            )

            mobilenet_tensor = mobilenet_tensor.unsqueeze(0)
            mobilenet_tensor = mobilenet_tensor.to(device)

            # MobileNetV2 prediction
            mobilenet_output = mobilenet_model(
                mobilenet_tensor
            )

            mobilenet_prediction = mobilenet_output.argmax(
                dim=1
            ).item()

            mobilenet_confidence = torch.softmax(
                mobilenet_output,
                dim=1
            ).max().item() * 100

            # Count correct predictions
            if custom_prediction == true_digit:
                custom_correct += 1

            if mobilenet_prediction == true_digit:
                mobilenet_correct += 1

            total += 1

            # Print results
            print("\nImage:", filename)
            print("True Digit:", true_digit)

            print(
                "Custom CNN:",
                custom_prediction,
                "| Confidence:",
                round(custom_confidence, 2), "%"
            )

            print(
                "MobileNetV2:",
                mobilenet_prediction,
                "| Confidence:",
                round(mobilenet_confidence, 2), "%"
            )


# Final Accuracy
custom_accuracy = (custom_correct / total) * 100

mobilenet_accuracy = (mobilenet_correct / total) * 100


print("\n========== REAL WORLD RESULTS ==========")

print(
    "Custom CNN Accuracy:",
    round(custom_accuracy, 2), "%"
)

print(
    "MobileNetV2 Accuracy:",
    round(mobilenet_accuracy, 2), "%"
)

print("Total Images:", total)