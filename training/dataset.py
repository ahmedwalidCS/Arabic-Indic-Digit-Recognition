import torch
import numpy as np
 
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset, ClassLabel


class ArabicDigitsDataset(Dataset):

    def __init__(self, hf_dataset):
        self.dataset = hf_dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):

        sample = self.dataset[index]

        # Get image
        image = sample["image"].convert("L")

        # Convert image to NumPy array
        image_array = np.array(image, dtype=np.uint8)

        # Convert image to Tensor
        image_tensor = torch.tensor(
            image_array,
            dtype=torch.float32
        )

        # Add channel dimension
        image_tensor = image_tensor.unsqueeze(0)

        # Normalize pixels
        image_tensor = image_tensor / 255.0

        # Get label
        label = torch.tensor(
            sample["label"],
            dtype=torch.long
        )

        return image_tensor, label

def get_data_loaders(batch_size=32):

    # Load original dataset
    dataset = load_dataset("MagedSaeed/MADBase")

    # Get original training data
    train_data = dataset["train"]

    # Convert labels to ClassLabel
    train_data = train_data.cast_column(
        "label",
        ClassLabel(
            num_classes=10,
            names=[str(i) for i in range(10)]
        )
    )

    # Split training data
    split_data = train_data.train_test_split(
        test_size=0.2,
        seed=42,
        stratify_by_column="label"
    )

    # Create Dataset objects
    training_set = ArabicDigitsDataset(split_data["train"])
    validation_set = ArabicDigitsDataset(split_data["test"])
    testing_set = ArabicDigitsDataset(dataset["test"])

    # Create DataLoaders
    train_loader = DataLoader(
        training_set,
        batch_size=batch_size,
        shuffle=True
    )

    validation_loader = DataLoader(
        validation_set,
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        testing_set,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, validation_loader, test_loader

if __name__ == "__main__":

    # Load DataLoaders
    train_loader, validation_loader, test_loader = get_data_loaders(
        batch_size=32
    )

    # Print dataset sizes
    print("Training Samples:", len(train_loader.dataset))
    print("Validation Samples:", len(validation_loader.dataset))
    print("Testing Samples:", len(test_loader.dataset))

    # Get one batch
    train_images, train_labels = next(iter(train_loader))

    # Print batch shapes
    print("\nTraining Batch:")
    print("Images:", train_images.shape)
    print("Labels:", train_labels.shape)