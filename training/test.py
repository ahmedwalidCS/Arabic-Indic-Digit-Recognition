import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from models.custom_cnn import CustomCNN
from training.dataset import get_data_loaders


# Select Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Load Data
_, _, test_loader = get_data_loaders(batch_size=32)


# Create Model
model = CustomCNN().to(device)


# Load Trained Weights
model.load_state_dict(
    torch.load("models/custom_cnn.pth", map_location=device, weights_only=True)
)


# Set Evaluation Mode
model.eval()


# Loss Function
criterion = nn.CrossEntropyLoss()


# Track Statistics
running_loss = 0.0
correct = 0
total = 0

all_predictions = []
all_labels = []

wrong_images = []
wrong_labels = []
wrong_predictions = []

# Disable Gradient Calculation
with torch.no_grad():

    for images, labels in test_loader:

        # Move Data to Device
        images = images.to(device)
        labels = labels.to(device)

        # Forward Pass
        outputs = model(images)

        # Calculate Loss
        loss = criterion(outputs, labels)

        # Get Predictions
        predictions = outputs.argmax(dim=1)

        # Update Statistics
        running_loss += loss.item() * images.size(0)

        correct += (predictions == labels).sum().item()

        total += labels.size(0)

        # Save Predictions and Actual Labels
        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        # Find Incorrect Predictions
        wrong_mask = predictions != labels

        # Save Wrong Images
        wrong_images.extend(
            images[wrong_mask].cpu().squeeze(1).numpy()
        )

        # Save Their True Labels
        wrong_labels.extend(
            labels[wrong_mask].cpu().numpy()
        )

        # Save Model Predictions
        wrong_predictions.extend(
            predictions[wrong_mask].cpu().numpy()
        )

# Calculate Final Metrics
test_loss = running_loss / total

test_accuracy = (correct / total) * 100


# Print Results
print("Test Loss:", round(test_loss, 4))

print("Test Accuracy:", round(test_accuracy, 2), "%")

print("Correct Predictions:", correct)

print("Total Samples:", total)


# Create Confusion Matrix
cm = confusion_matrix(all_labels, all_predictions)

# Calculate Accuracy For Each Digit
print("\nPer-Class Accuracy:")

for i in range(10):

    # Total images of this digit
    total_class = cm[i].sum()

    # Correct predictions for this digit
    correct_class = cm[i, i]

    # Calculate accuracy
    accuracy = (correct_class / total_class) * 100

    print(f"Digit {i}: {accuracy:.2f}%")

# Display Confusion Matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=list(range(10))
)

display.plot(cmap="Blues", values_format="d")

plt.title("Arabic Digits Confusion Matrix")

plt.show()

# Display Misclassified Images

plt.figure(figsize=(12, 10))

for i in range(min(25, len(wrong_images))):

    plt.subplot(5, 5, i + 1)

    plt.imshow(wrong_images[i], cmap="gray")

    plt.title(
        f"True: {wrong_labels[i]} | Pred: {wrong_predictions[i]}"
    )

    plt.axis("off")

plt.tight_layout()

plt.show()