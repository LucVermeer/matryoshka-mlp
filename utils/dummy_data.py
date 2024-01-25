import torch
import random
from torch.utils.data import DataLoader, Dataset


class DummyDataset(Dataset):
    def __init__(self, num_samples, image_size, num_classes):
        self.num_samples = num_samples
        self.image_size = image_size
        self.num_classes = num_classes

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Generate a random image (3 channels for RGB)
        image = torch.randn(3, self.image_size, self.image_size)
        # Generate a random label
        label = random.randint(0, self.num_classes - 1)
        return image, label


def load_dummy_data(image_size, num_classes, subset_percent=0.001, batch_size=1):
    # Define the size of the dummy dataset
    dummy_dataset_size = 10000  # You can adjust this number as needed

    # Calculate subset size
    subset_size = int(dummy_dataset_size * subset_percent)

    # Create a dummy dataset
    dummy_dataset = DummyDataset(subset_size, image_size, num_classes)

    # Create a DataLoader for the dummy dataset
    dummy_loader = DataLoader(dummy_dataset, batch_size=batch_size, shuffle=False)
    return dummy_loader
