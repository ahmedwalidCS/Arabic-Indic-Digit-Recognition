import time
import torch
import torch.nn as nn
import torch.optim as optim

from models.custom_cnn import CustomCNN
from training.dataset import get_data_loaders


# Select Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Hyperparameters
batch_size = 32
learning_rate = 0.001
num_epochs = 10


# Create Model
model = CustomCNN().to(device)


# Loss Function
criterion = nn.CrossEntropyLoss()


# Optimizer
optimizer = optim.Adam(
    model.parameters(),
    lr=learning_rate
)


# Load Data
train_loader, validation_loader, test_loader = get_data_loaders(
    batch_size=batch_size
)


def train_one_epoch(model, train_loader, criterion, optimizer, device):

    # Set model to training mode
    model.train()

    # Track total loss
    running_loss = 0.0

    # Loop through batches
    for images, labels in train_loader:

        # Move data to GPU
        images = images.to(device)
        labels = labels.to(device)

        # Clear old gradients
        optimizer.zero_grad()

        # Forward Pass
        outputs = model(images)

        # Calculate Loss
        loss = criterion(outputs, labels)

        # Backpropagation
        loss.backward()

        # Update weights
        optimizer.step()

        # Accumulate loss
        running_loss += loss.item() * images.size(0)

    # Calculate average loss
    epoch_loss = running_loss / len(train_loader.dataset)

    return epoch_loss


def validate_one_epoch(model, validation_loader, criterion, device):

    # Set model to evaluation mode
    model.eval()

    # Track loss and accuracy
    running_loss = 0.0
    correct = 0
    total = 0

    # Disable gradient calculation
    with torch.no_grad():

        # Loop through batches
        for images, labels in validation_loader:

            # Move data to GPU
            images = images.to(device)
            labels = labels.to(device)

            # Forward Pass
            outputs = model(images)

            # Calculate Loss
            loss = criterion(outputs, labels)

            # Get predictions
            predictions = outputs.argmax(dim=1)

            # Accumulate loss
            running_loss += loss.item() * images.size(0)

            # Count correct predictions
            correct += (predictions == labels).sum().item()

            # Count total samples
            total += labels.size(0)

    # Calculate average loss
    epoch_loss = running_loss / len(validation_loader.dataset)

    # Calculate accuracy
    accuracy = (correct / total) * 100

    return epoch_loss, accuracy


# Print Setup Information
print("Device:", device)

print("\nData Loaders:")
print("Training Samples:", len(train_loader.dataset))
print("Validation Samples:", len(validation_loader.dataset))
print("Testing Samples:", len(test_loader.dataset))

print("\nTraining Batches:", len(train_loader))
print("Validation Batches:", len(validation_loader))
print("Testing Batches:", len(test_loader))

print("\nModel:")
print(model)

if device.type == "cuda":
    torch.cuda.synchronize()

start_time = time.perf_counter()

# Training Loop
for epoch in range(num_epochs):

    # Train Model
    train_loss = train_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer,
        device
    )

    # Validate Model
    val_loss, val_accuracy = validate_one_epoch(
        model,
        validation_loader,
        criterion,
        device
    )

    # Print Results
    print(f"\nEpoch [{epoch + 1}/{num_epochs}]")

    print(f"Training Loss: {train_loss:.4f}")

    print(f"Validation Loss: {val_loss:.4f}")

    print(f"Validation Accuracy: {val_accuracy:.2f}%")

if device.type == "cuda":
    torch.cuda.synchronize()

end_time = time.perf_counter()

training_time = end_time - start_time

print("\nTraining Time:", round(training_time, 2), "seconds")
print(
    "Training Time:",
    round(training_time / 60, 2),
    "minutes"
)

# Save Model
torch.save(model.state_dict(), "models/custom_cnn.pth")

print("\nModel Saved Successfully!")