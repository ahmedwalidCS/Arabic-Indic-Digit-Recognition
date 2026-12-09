import torch
import torch.nn as nn
import torch.optim as optim
import time

from models.mobilenetv2 import MobileNetV2
from training.mobilenet_dataset import get_mobilenet_data_loaders


# Device Configuration
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Hyperparameters
batch_size = 32
learning_rate = 0.001
num_epochs = 10


# Load Model
model = MobileNetV2().to(device)

# Loss Function
criterion = nn.CrossEntropyLoss()

# Optimizer
optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=learning_rate
)

# Load Data
train_loader, validation_loader, test_loader = (
    get_mobilenet_data_loaders(batch_size=batch_size)
)


# Training Function
def train_one_epoch(model, train_loader, criterion, optimizer, device):

    model.train()

    running_loss = 0.0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * images.size(0)

    epoch_loss = running_loss / len(train_loader.dataset)

    return epoch_loss


# Validation Function
def validate_one_epoch(model, validation_loader, criterion, device):

    model.eval()

    running_loss = 0.0

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in validation_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            predictions = outputs.argmax(dim=1)

            running_loss += loss.item() * images.size(0)

            correct += (predictions == labels).sum().item()

            total += labels.size(0)

    epoch_loss = running_loss / len(validation_loader.dataset)

    accuracy = (correct / total) * 100

    return epoch_loss, accuracy


# Print Information
print("Device:", device)

print("\nTraining Samples:", len(train_loader.dataset))
print("Validation Samples:", len(validation_loader.dataset))
print("Testing Samples:", len(test_loader.dataset))

print("\nModel:")
print(model)


# Start Training
start_time = time.time()

for epoch in range(num_epochs):

    train_loss = train_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer,
        device
    )

    val_loss, val_accuracy = validate_one_epoch(
        model,
        validation_loader,
        criterion,
        device
    )

    print(f"\nEpoch [{epoch + 1}/{num_epochs}]")

    print(f"Training Loss: {train_loss:.4f}")

    print(f"Validation Loss: {val_loss:.4f}")

    print(f"Validation Accuracy: {val_accuracy:.2f}%")


# Calculate Training Time
training_time = time.time() - start_time

print(f"\nTraining Time: {training_time:.2f} seconds")


# Save Model
torch.save(
    model.state_dict(),
    "models/mobilenetv2.pth"
)

print("\nMobileNetV2 Saved Successfully!")