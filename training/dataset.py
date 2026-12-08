import torch
import numpy as np
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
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


if __name__ == "__main__":

    # Load dataset
    dataset = load_dataset("MagedSaeed/MADBase")

    train_data = dataset["train"]

    # Convert labels to ClassLabel
    train_data = train_data.cast_column(
        "label",
        ClassLabel(
            num_classes=10,
            names=[str(i) for i in range(10)]
        )
    )

    # Split training and validation
    split_data = train_data.train_test_split(
        test_size=0.2,
        seed=42,
        stratify_by_column="label"
    )

    training_set = ArabicDigitsDataset(split_data["train"])
    
    train_loader = DataLoader(
    training_set,
    batch_size=32,
    shuffle=True
    )

    images, labels = next(iter(train_loader))

    print("\nBatch Images Shape:", images.shape)
    print("Batch Labels Shape:", labels.shape)
    # Get one sample
    image, label = training_set[0]

    print("Image Shape:", image.shape)
    print("Image Data Type:", image.dtype)

    print("Label:", label)

    print("Minimum Pixel:", image.min().item())
    print("Maximum Pixel:", image.max().item())