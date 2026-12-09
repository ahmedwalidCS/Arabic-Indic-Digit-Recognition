import torch
from PIL import Image

from models.custom_cnn import CustomCNN
from models.mobilenetv2 import MobileNetV2

from training.mobilenet_dataset import mobilenet_transform


# Select Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Load Custom CNN
custom_model = CustomCNN().to(device)

custom_model.load_state_dict(
    torch.load(
        "models/custom_cnn.pth",
        map_location=device,
        weights_only=True
    )
)

custom_model.eval()


# Load MobileNetV2
mobilenet_model = MobileNetV2().to(device)

mobilenet_model.load_state_dict(
    torch.load(
        "models/mobilenetv2.pth",
        map_location=device,
        weights_only=True
    )
)

mobilenet_model.eval()


def predict_digits(digit_images, selected_model):

    predictions = []
    confidences = []

    for digit_image in digit_images:

        # Prepare Image
        if selected_model == "Custom CNN":

            normalized_image = digit_image.astype("float32") / 255.0

            image_tensor = torch.tensor(
                normalized_image,
                dtype=torch.float32
            )

            image_tensor = image_tensor.unsqueeze(0).unsqueeze(0)

            model = custom_model

        else:

            pil_image = Image.fromarray(digit_image)

            image_tensor = mobilenet_transform(pil_image)

            image_tensor = image_tensor.unsqueeze(0)

            model = mobilenet_model

        # Move Image to Device
        image_tensor = image_tensor.to(device)

        # Prediction
        with torch.no_grad():

            outputs = model(image_tensor)

            probabilities = torch.softmax(outputs, dim=1)

            prediction = outputs.argmax(dim=1)

            confidence = probabilities.max(dim=1).values

        # Store Results
        predictions.append(prediction.item())

        confidences.append(
            confidence.item() * 100
        )

    # Combine Predictions
    final_number = "".join(
        str(digit) for digit in predictions
    )

    return predictions, confidences, final_number