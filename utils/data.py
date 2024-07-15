import torch
import random
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from PIL import Image
import os
import xml.etree.ElementTree as ET
from pathlib import Path

# Import ViT_H_14_Weights.IMAGENET1K_SWAG_E2E_V1.transforms
from torchvision.models import vit_h_14, ViT_H_14_Weights



DATA_PATH = "/scratch-nvme/ml-datasets/imagenet/ILSVRC/Data/CLS-LOC/"
LABEL_PATH = "/scratch-nvme/ml-datasets/imagenet/ILSVRC/Annotations/CLS-LOC/"
NUM_LAYERS = 12
IMAGE_SIZE = 224
CLASSES_FILE = "/scratch-nvme/ml-datasets/imagenet/LOC_synset_mapping.txt"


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


def load_dummy_data(image_size, num_classes, subset_percent=0.01, batch_size=1, batches=None):
    # Define the size of the dummy dataset
    dummy_dataset_size = 500

    # Calculate subset size
    subset_size = int(dummy_dataset_size * subset_percent)

    if batches:
        subset_size = batches * batch_size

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
    def __init__(self, data_path, label_path, classes_file, mode='train', transform=None):
        self.data_path = data_path
        self.label_path = label_path
        self.transform = transform
        self.label_mapping = load_class_index_mapping(classes_file)
        self.data = []
        self.mode = mode

        # Check if data_path contains subdirectories (training set structure)
        if any(os.path.isdir(os.path.join(data_path, i)) for i in os.listdir(data_path)):
            # If there are directories, assume it's a training set with subdirectories for each class
            for class_dir in os.listdir(data_path):
                class_path = os.path.join(data_path, class_dir)
                # List all images in each class directory
                self.data.extend([os.path.join(class_dir, img) for img in os.listdir(class_path)])
        else:
            # Otherwise, it's a validation or test set where all images are in the main directory
            self.data = os.listdir(data_path)

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        relative_img_path = self.data[idx]
        img_path = os.path.join(self.data_path, relative_img_path)
        img = Image.open(img_path).convert("RGB")
        
        if self.mode == 'train':
            class_folder = os.path.dirname(relative_img_path)
            label = self.label_mapping[class_folder]

        else:
            xml_path = os.path.join(self.label_path, relative_img_path.replace(".JPEG", ".xml"))
            label_wordnet_id = parse_xml_label(xml_path)
            label = self.label_mapping[label_wordnet_id]

        if self.transform:
            img = self.transform(img)

        return img, label


    # def __getitem__(self, idx):
    #     relative_img_path = self.data[idx]
    #     img_path = os.path.join(self.data_path, relative_img_path)
    #     img = Image.open(img_path).convert("RGB")

    #     # Construct XML path by changing the base path and extension
    #     xml_filename = relative_img_path.replace(".JPEG", ".xml")
    #     class_folder = os.path.dirname(relative_img_path)  # Get the class folder part of path
    #     # print(f"All folders: {self.label_path}, {class_folder}, {xml_filename}")
    #     if self.mode == 'train':
    #         xml_path = os.path.join(self.label_path, xml_filename)
    #     else:
    #         xml_path = os.path.join(self.label_path, class_folder, xml_filename)
        
    #     label_wordnet_id = parse_xml_label(xml_path)
    #     label = self.label_mapping[label_wordnet_id]

    #     if self.transform:
    #         img = self.transform(img)

    #     return img, label


def load_data(image_size, subset_percent=1, batch_size=64, batches=None, mode=None, seed=10, model='vit_b_16'):
    assert mode in ['train', 'val', 'test'], f"Mode should either be 'train', 'val' or 'test. Got {mode}."
    if model == 'vit_b_16':
        transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
            ]
        )
    elif model == 'vit_h_14':
        '''The inference transforms are available at ViT_H_14_Weights.IMAGENET1K_SWAG_E2E_V1.transforms and perform the following preprocessing operations: Accepts PIL.Image, batched (B, C, H, W) and single (C, H, W) image torch.Tensor objects. 
        The images are resized to resize_size=[518] using interpolation=InterpolationMode.BICUBIC, followed by a central crop of crop_size=[518]. 
        Finally the values are first rescaled to [0.0, 1.0] and then normalized using mean=[0.485, 0.456, 0.406] and std=[0.229, 0.224, 0.225].'''
        transform = ViT_H_14_Weights.IMAGENET1K_SWAG_E2E_V1.transforms
        print(transform)
        transform = transform()
    else:
        raise ValueError(f"Model {model} not supported. Supported models are 'vit_b_16' and 'vit_h_14'.")





    full_dataset = CustomImageNetDataset(DATA_PATH + mode, LABEL_PATH + mode, CLASSES_FILE, mode=mode, transform=transform)
    # print(f"Loaded {len(full_dataset)} images for {mode} mode")
    if batches:
        subset_size = batches * batch_size
    else:
        subset_size = int(len(full_dataset) * subset_percent)
    random.seed(seed)
    subset_indices = random.sample(range(len(full_dataset)), subset_size)

    subset_dataset = torch.utils.data.Subset(full_dataset, subset_indices)
    print(f"Using {len(subset_dataset)} images for {mode} mode")
    test_loader = torch.utils.data.DataLoader(
        subset_dataset, batch_size=batch_size, shuffle=False
    )
    return test_loader
