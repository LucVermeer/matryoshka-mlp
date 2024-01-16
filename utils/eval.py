import torch
import torch.nn as nn
from torchvision import datasets, transforms
from functools import partial
from models.vit_b_16 import VisionTransformer
import random

DATA_PATH = "/scratch-nvme/ml-datasets/imagenet/ILSVRC/Data/CLS-LOC/test"
NUM_LAYERS = 12


def load_data(image_size, subset_percent=0.0001):
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ]
    )

    full_dataset = datasets.ImageFolder(root=DATA_PATH, transform=transform)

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
    assert device.type == "cuda"
    image_size = 224
    test_loader = load_data(image_size)

    m_lists = [
        [3072] * NUM_LAYERS,
        [1536] * NUM_LAYERS,
        [768] * NUM_LAYERS,
        [384] * NUM_LAYERS,
    ]

    for m_list in m_lists:
        model = VisionTransformer(
            image_size=image_size,
            patch_size=16,
            hidden_dim=768,
            num_heads=12,
            num_layers=NUM_LAYERS,
            mlp_dim=3072,
            num_classes=1000,
            dropout=0.0,
            m_list=m_list,
        ).to(device)

        model.load_state_dict("weights/vit_b_16_mat.pth")

        accuracy = evaluate_model(model, test_loader, device)
        print(f"m_list={m_list[0]}: Accuracy = {accuracy}%")


if __name__ == "__main__":
    main()
