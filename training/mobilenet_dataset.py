import torch

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from datasets import load_dataset, ClassLabel


# Image Transformations
mobilenet_transform = transforms.Compose([

    # Convert Grayscale to RGB
    transforms.Grayscale(num_output_channels=3),

    # Resize Image
    transforms.Resize((224, 224)),

    # Convert Image to Tensor
    transforms.ToTensor(),

    # Normalize Image
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


class MobileNetDigitsDataset(Dataset):

    def __init__(self, hf_dataset):

        self.dataset = hf_dataset

    def __len__(self):

        return len(self.dataset)

    def __getitem__(self, index):

        sample = self.dataset[index]

        image = sample["image"].convert("L")

        image_tensor = mobilenet_transform(image)

        label = torch.tensor(
            sample["label"],
            dtype=torch.long
        )

        return image_tensor, label


def get_mobilenet_data_loaders(batch_size=32):

    dataset = load_dataset("MagedSaeed/MADBase")

    train_data = dataset["train"]

    train_data = train_data.cast_column(
        "label",
        ClassLabel(
            num_classes=10,
            names=[str(i) for i in range(10)]
        )
    )

    split_data = train_data.train_test_split(
        test_size=0.2,
        seed=42,
        stratify_by_column="label"
    )

    training_set = MobileNetDigitsDataset(
        split_data["train"]
    )

    validation_set = MobileNetDigitsDataset(
        split_data["test"]
    )

    testing_set = MobileNetDigitsDataset(
        dataset["test"]
    )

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

    train_loader, validation_loader, test_loader = (
        get_mobilenet_data_loaders(batch_size=32)
    )

    print("Training Samples:", len(train_loader.dataset))
    print("Validation Samples:", len(validation_loader.dataset))
    print("Testing Samples:", len(test_loader.dataset))

    images, labels = next(iter(train_loader))

    print("\nBatch Information:")
    print("Images Shape:", images.shape)
    print("Labels Shape:", labels.shape)