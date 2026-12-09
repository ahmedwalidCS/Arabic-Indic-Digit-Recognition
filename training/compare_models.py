import os
import torch

from models.custom_cnn import CustomCNN
from models.mobilenetv2 import MobileNetV2


def count_parameters(model):
    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return total_parameters, trainable_parameters


def get_model_size(path):
    size_bytes = os.path.getsize(path)
    size_mb = size_bytes / (1024 * 1024)

    return size_mb


models_info = [
    {
        "name": "Custom CNN",
        "model": CustomCNN(),
        "path": "models/custom_cnn.pth"
    },
    {
        "name": "MobileNetV2",
        "model": MobileNetV2(),
        "path": "models/mobilenetv2.pth"
    }
]


for item in models_info:

    model = item["model"]

    total, trainable = count_parameters(model)

    size = get_model_size(item["path"])

    print("\nModel:", item["name"])
    print("Total Parameters:", f"{total:,}")
    print("Trainable Parameters:", f"{trainable:,}")
    print("Model File Size:", round(size, 2), "MB")