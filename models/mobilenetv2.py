import torch
import torch.nn as nn

from torchvision import models
from torchvision.models import MobileNet_V2_Weights


class MobileNetV2(nn.Module):

    def __init__(self):

        super().__init__()

        # Load Pretrained MobileNetV2
        self.model = models.mobilenet_v2(
            weights=MobileNet_V2_Weights.DEFAULT
        )

        # Freeze Feature Extraction Layers
        for parameter in self.model.features.parameters():
            parameter.requires_grad = False

        # Get Number of Input Features
        in_features = self.model.classifier[1].in_features

        # Replace Original Classifier
        self.model.classifier[1] = nn.Linear(
            in_features,
            10
        )

    def forward(self, x):

        return self.model(x)