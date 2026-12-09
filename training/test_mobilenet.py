import torch
import torch.nn as nn

from models.mobilenetv2 import MobileNetV2
from training.mobilenet_dataset import get_mobilenet_data_loaders


# Device Configuration
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Load Data
train_loader, validation_loader, test_loader = (
    get_mobilenet_data_loaders(batch_size=32)
)

# Load Model
model = MobileNetV2().to(device)

model.load_state_dict(
    torch.load(
        "models/mobilenetv2.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()

# Loss Function
criterion = nn.CrossEntropyLoss()

# Testing
running_loss = 0.0
correct = 0
total = 0

# Confusion Matrix
confusion = torch.zeros(10, 10, dtype=torch.int64)

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        loss = criterion(outputs, labels)

        predictions = outputs.argmax(dim=1)

        running_loss += loss.item() * images.size(0)

        correct += (predictions == labels).sum().item()

        total += labels.size(0)

        for true_label, predicted_label in zip(labels, predictions):

            confusion[true_label.item(), predicted_label.item()] += 1


# Calculate Results
test_loss = running_loss / total

accuracy = (correct / total) * 100

print("Test Loss:", round(test_loss, 4))

print("Test Accuracy:", round(accuracy, 2), "%")

print("Correct Predictions:", correct)

print("Total Samples:", total)

print("\nConfusion Matrix:")
print(confusion)

# Per-Class Accuracy
print("\nPer-Class Accuracy:")

for i in range(10):

    class_correct = confusion[i, i].item()

    class_total = confusion[i].sum().item()

    class_accuracy = (class_correct / class_total) * 100

    print(f"Digit {i}: {class_accuracy:.2f}%")