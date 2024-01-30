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
from utils.data import load_dummy_data, load_data
import numpy as np
from utils.eval import load_data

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


def process_layer_outputs(layer_outputs, n_neurons=100):
    # Concatenate all batches
    concatenated = torch.cat(layer_outputs, dim=0)

    # print(f"Shape of concatenated: {concatenated.shape}")

    # Compute the mean and std across B and T dimensions
    mean_scores = concatenated.mean(dim=[0, 1])
    std_scores = concatenated.std(dim=[0, 1])

    # Sort scores and select top 50
    top_scores, top_indices = torch.topk(mean_scores, n_neurons, sorted=True)
    top_stds = std_scores[top_indices]

    return top_scores, top_stds


def plot_scores(neuron_importance, n_neurons=100):
    plt.figure(figsize=(15, 10))
    max_score = max(
        [
            process_layer_outputs(layer_outputs)[0].max()
            for layer_outputs in neuron_importance.values()
        ]
    )

    for i, (layer_idx, layer_outputs) in enumerate(neuron_importance.items()):
        top_scores, top_stds = process_layer_outputs(layer_outputs, n_neurons=100)

        # Plotting
        plt.subplot(3, 4, i + 1)
        plt.errorbar(range(1, n_neurons + 1), top_scores, yerr=top_stds, fmt="o")
        plt.title(f"Layer {layer_idx}")
        plt.ylim(0, max_score)
        plt.xlabel("Neuron Rank")
        plt.ylabel("Score")
        plt.grid(True)

    plt.tight_layout()
    plt.show()
    plt.savefig("assets/neuron_importance.png")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_loader = load_data(IMAGE_SIZE, classes_file=CLASSES_FILE, subset_percent=0.01)
    # test_loader = load_dummy_data(IMAGE_SIZE, num_classes=1000)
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
    plot_scores(neuron_importance, n_neurons=3072)


if __name__ == "__main__":
    main()
