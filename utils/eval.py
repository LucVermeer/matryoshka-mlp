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
from utils.data import load_dummy_data, load_data
import argparse

DATA_PATH = "/scratch-nvme/ml-datasets/imagenet/ILSVRC/Data/CLS-LOC/val"
LABEL_PATH = "/scratch-nvme/ml-datasets/imagenet/ILSVRC/Annotations/CLS-LOC/val"
NUM_LAYERS = 12
IMAGE_SIZE = 224
CLASSES_FILE = "/scratch-nvme/ml-datasets/imagenet/LOC_synset_mapping.txt"

# Init logging
import logging

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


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

argparser = argparse.ArgumentParser()
argparser.add_argument("--kfac", action="store_true", help="Use KFAC loss")

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_loader = load_data(IMAGE_SIZE, classes_file=CLASSES_FILE)

    m_lists = [
        [3072] * NUM_LAYERS,
        # [3072] * (NUM_LAYERS - 1) + [3070]
        [int(3072*0.9)] * NUM_LAYERS,
        [2265, 2468, 2586, 2712, 2875, 2860, 2879, 2853, 2860, 2894, 2958, 2967]
        # [768] * NUM_LAYERS,
        # [10] * NUM_LAYERS,
    ]
    if argparser.parse_args().kfac:
        loss_type = "kfac"
    print(f"Evaluating for loss_type: {loss_type}")
    for m_list in m_lists:
        model = VisionTransformer(
            image_size=IMAGE_SIZE,
            patch_size=16,
            hidden_dim=768,
            num_heads=12,
            num_layers=NUM_LAYERS,
            mlp_dim=3072,
            num_classes=1000,
            dropout=0.0,
            m_list=m_list,
        ).to(device)


        model.load_state_dict(torch.load(f"weights/vit_b_16_reordered_{loss_type}.pth"))

        start = time.time()
        accuracy = evaluate_model(model, test_loader, device)
        end = time.time()

        print(f"last layer hdim ={m_list[-1]}: Accuracy = {accuracy}%")
        print(f"last layer hdim ={m_list[-1]}: Time = {end - start}")
    

    
    print(f"Evaluating without reordering")
    for m_list in m_lists:
        model = VisionTransformer(
            image_size=IMAGE_SIZE,
            patch_size=16,
            hidden_dim=768,
            num_heads=12,
            num_layers=NUM_LAYERS,
            mlp_dim=3072,
            num_classes=1000,
            dropout=0.0,
            m_list=m_list,
        ).to(device)


        model.load_state_dict(torch.load(f"weights/vit_b_16_mat.pth"))

        start = time.time()
        accuracy = evaluate_model(model, test_loader, device)
        end = time.time()

        print(f"last layer hdim ={m_list[-1]}: Accuracy = {accuracy}%")
        print(f"last layer hdim ={m_list[-1]}: Time = {end - start}")


if __name__ == "__main__":
    main()
