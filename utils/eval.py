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


def load_data(image_size, classes_file, subset_percent=0.1):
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
        subset_dataset, batch_size=64, shuffle=False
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


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_loader = load_data(IMAGE_SIZE, classes_file=CLASSES_FILE)

    # pretrained_model = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1).to(device)
    # accuracy = evaluate_model(pretrained_model, test_loader, device)
    # print(f"Pretrained: Accuracy = {accuracy}%")
    # print state dict

    m_lists = [
        [3072] * NUM_LAYERS,
        [1536] * NUM_LAYERS,
        [768] * NUM_LAYERS,
        [384] * NUM_LAYERS,
    ]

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

        model.load_state_dict(torch.load("weights/vit_b_16_mat.pth"))

        start = time.time()
        accuracy = evaluate_model(model, test_loader, device)
        end = time.time()

        print(f"m_list={m_list[0]}: Accuracy = {accuracy}%")
        print(f"m_list={m_list[0]}: Time = {end - start}")

    # print(pretrained_model.state_dict().keys())
    # # Write state dict keys to a txt file
    # with open("weights/vit_b_16_mat_vanilla.txt", "w") as file:
    #     for key in pretrained_model.state_dict().keys():
    #         file.write(key + "\n")

    # with open("weights/vit_b_16_mat.txt", "w") as file:
    #     for key in model.state_dict().keys():
    #         file.write(key + "\n")

    # with open("weights/weight_keys.txt", "w") as file:
    #     for key in torch.load("weights/vit_b_16_mat.pth").keys():
    #         file.write(key + "\n")

    # print(model.state_dict().keys())


if __name__ == "__main__":
    main()
