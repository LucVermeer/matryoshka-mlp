import os
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from utils.settings import CLASSES_FILE, DATA_PATH, IMAGE_SIZE, LABEL_PATH


class DummyDataset(Dataset):
    def __init__(self, num_samples: int, image_size: int, num_classes: int):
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


def load_dummy_data(
    image_size: int, num_classes: int, subset_percent: float = 0.01, batch_size: int = 1
) -> DataLoader:
    """Return a small synthetic dataloader to sanity-check the pipeline."""
    dummy_dataset_size = 500

    # Calculate subset size
    subset_size = int(dummy_dataset_size * subset_percent)

    # Create a dummy dataset
    dummy_dataset = DummyDataset(subset_size, image_size, num_classes)

    # Create a DataLoader for the dummy dataset
    dummy_loader = DataLoader(dummy_dataset, batch_size=batch_size, shuffle=False)
    return dummy_loader


def parse_xml_label(xml_file):
    tree = ET.parse(xml_file)
    root = tree.getroot()
    object = root.find("object")
    label = object.find("name").text
    return label


def load_class_index_mapping(classes_file):
    with open(classes_file, "r") as file:
        lines = file.readlines()
    return {line.split()[0]: idx for idx, line in enumerate(lines)}


class CustomImageNetDataset(torch.utils.data.Dataset):
    def __init__(self, data_path: Path, label_path: Path, classes_file: Path, transform=None):
        self.data_path = data_path
        self.label_path = label_path
        self.transform = transform
        self.data = os.listdir(data_path)
        self.label_mapping = load_class_index_mapping(classes_file)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_name = self.data[idx]
        img_path = os.path.join(self.data_path, img_name)
        img = Image.open(img_path).convert("RGB")

        xml_path = os.path.join(self.label_path, img_name.replace(".JPEG", ".xml"))
        label_wordnet_id = parse_xml_label(xml_path)
        label = self.label_mapping[label_wordnet_id]

        if self.transform:
            img = self.transform(img)

        return img, label


def load_data(
    image_size: int,
    classes_file: Path = CLASSES_FILE,
    subset_percent: float = 0.1,
    batch_size: int = 64,
) -> DataLoader:
    """Load a subset of ImageNet-val for evaluation."""
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ]
    )

    full_dataset = CustomImageNetDataset(DATA_PATH, LABEL_PATH, classes_file, transform)

    subset_size = int(len(full_dataset) * subset_percent)
    subset_indices = random.sample(range(len(full_dataset)), subset_size)

    subset_dataset = torch.utils.data.Subset(full_dataset, subset_indices)
    test_loader = torch.utils.data.DataLoader(
        subset_dataset, batch_size=batch_size, shuffle=False
    )
    return test_loader
