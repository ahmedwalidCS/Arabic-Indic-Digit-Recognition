import time
import torch

from models.custom_cnn import CustomCNN
from models.mobilenetv2 import MobileNetV2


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


def benchmark(model, input_tensor):

    # Warm-up
    with torch.inference_mode():
        for i in range(50):
            model(input_tensor)

    if device.type == "cuda":
        torch.cuda.synchronize()

    # Start measuring
    start_time = time.perf_counter()

    with torch.inference_mode():
        for i in range(500):
            model(input_tensor)

    if device.type == "cuda":
        torch.cuda.synchronize()

    end_time = time.perf_counter()

    total_time = end_time - start_time

    average_time = (total_time / 500) * 1000

    return average_time


# Create sample inputs
custom_input = torch.randn(1, 1, 28, 28).to(device)

mobilenet_input = torch.randn(1, 3, 224, 224).to(device)


# Measure inference time
custom_time = benchmark(custom_model, custom_input)

mobilenet_time = benchmark(mobilenet_model, mobilenet_input)


print("\nInference Time Comparison")
print("-------------------------")

print("Custom CNN:", round(custom_time, 4), "ms")

print("MobileNetV2:", round(mobilenet_time, 4), "ms")