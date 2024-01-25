import torch
import torch.nn as nn
from torchvision import datasets, transforms
from functools import partial
from models.vit_b_16 import VisionTransformer
from torchvision.models import vit_b_16, ViT_B_16_Weights
import random
import xml.etree.ElementTree as ET
from PIL import Image
import os
from pathlib import Path
import time
from collections import defaultdict
import matplotlib.pyplot as plt

# Init logging
import logging

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


DATA_PATH = "/scratch-nvme/ml-datasets/imagenet/ILSVRC/Data/CLS-LOC/val"
LABEL_PATH = "/scratch-nvme/ml-datasets/imagenet/ILSVRC/Annotations/CLS-LOC/val"
NUM_LAYERS = 12
IMAGE_SIZE = 224
CLASSES_FILE = "/scratch-nvme/ml-datasets/imagenet/LOC_synset_mapping.txt"
BATCH_SIZE = 64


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
    def __init__(self, data_path, label_path, classes_file, transform=None):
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


def load_data(image_size, classes_file, subset_percent=0.001):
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
        subset_dataset, batch_size=BATCH_SIZE, shuffle=False
    )
    return test_loader


def evaluate_model(model, test_loader, device):
    model.eval()
    correct_top1 = 0
    correct_top5 = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            # log label
            # print(f"Label: {labels}")
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, top5_preds = torch.topk(outputs.data, k=5, dim=1)
            correct_top1 += (top5_preds[:, 0] == labels).sum().item()
            correct_top5 += (top5_preds == labels.view(-1, 1)).sum().item()
            total += labels.size(0)
    top1_accuracy = 100 * correct_top1 / total
    top5_accuracy = 100 * correct_top5 / total
    return top1_accuracy, top5_accuracy


def collect_neuron_importance(model, test_loader, device):
    model.eval()
    abs_outputs_collection = defaultdict(list)

    with torch.no_grad():
        for images, labels in test_loader:
            # log label
            # print(f"Label: {labels}")
            images, labels = images.to(device), labels.to(device)
            _, abs_outputs = model(images)

            # Collect absolute outputs from each layer
            for layer_idx, abs_output in enumerate(abs_outputs):
                abs_outputs_collection[layer_idx].append(abs_output.cpu())

    return abs_outputs_collection


def plot_neuron_importance(neuron_importance):
    num_layers = len(neuron_importance)
    plt.figure(figsize=(15, num_layers * 5))

    for i, (layer_idx, abs_outputs) in enumerate(neuron_importance.items()):
        # Stack all absolute outputs for this layer
        layer_outputs = torch.stack(abs_outputs)

        # Verify the shape of layer_outputs
        print(f"Layer {layer_idx} output shape: {layer_outputs.shape}")  # For debugging

        # Calculate mean and std along the batch and sequence dimension
        mean_scores = layer_outputs.mean(
            dim=[0, 1]
        )  # Averaging across batch and sequence
        std_scores = layer_outputs.std(dim=[0, 1])  # Std. dev across batch and sequence

        # Check the size of mean_scores
        print(
            f"Layer {layer_idx} mean scores size: {mean_scores.shape}"
        )  # For debugging

        # Sort neurons based on mean score and select top 50
        top_neurons = torch.argsort(mean_scores, descending=True)[:50]
        if top_neurons.max() >= mean_scores.size(0):
            print(
                f"Error: Index out of bounds in Layer {layer_idx}. Max index: {top_neurons.max()}, Mean scores size: {mean_scores.size(0)}"
            )
            continue

        top_mean_scores = mean_scores[top_neurons]
        top_std_scores = std_scores[top_neurons]

        # Plotting
        plt.subplot(num_layers, 1, i + 1)
        plt.errorbar(range(50), top_mean_scores, yerr=top_std_scores, fmt="o")
        plt.title(f"Layer {layer_idx} - Top 50 Neurons")
        plt.xlabel("Neuron Rank")
        plt.ylabel("Mean Score (with Std Dev)")
        plt.grid(True)

    plt.tight_layout()
    plt.savefig("assets/neuron_importance.png")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_loader = load_data(IMAGE_SIZE, classes_file=CLASSES_FILE)
    model = VisionTransformer(
        image_size=IMAGE_SIZE,
        patch_size=16,
        hidden_dim=768,
        num_heads=12,
        num_layers=NUM_LAYERS,
        mlp_dim=3072,
        num_classes=1000,
        dropout=0.0,
        collect_abs_outputs=True,
    ).to(device)

    model.load_state_dict(torch.load("weights/vit_b_16_mat.pth"))
    model.eval()

    neuron_importance = collect_neuron_importance(model, test_loader, device)
    plot_neuron_importance(neuron_importance)


if __name__ == "__main__":
    main()
