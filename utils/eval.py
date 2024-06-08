import argparse
import time
from pathlib import Path

import torch

from models.vit_b_16 import VisionTransformer
from utils.data import load_data
from utils.settings import CLASSES_FILE, DEFAULT_WEIGHTS, IMAGE_SIZE, NUM_LAYERS

# Init logging
import logging

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def evaluate_model(model: VisionTransformer, test_loader, device) -> tuple[float, float]:
    """Compute top-1/top-5 accuracy over a loader."""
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
argparser.add_argument(
    "--loss-type",
    choices=["mag", "grad", "kfac"],
    default="mag",
    help="Importance metric used to produce reordered weights (default: mag).",
)

def main():
    args = argparser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_loader = load_data(IMAGE_SIZE, classes_file=CLASSES_FILE)

    m_lists = [
        [3072] * NUM_LAYERS,
        # [3072] * (NUM_LAYERS - 1) + [3070]
        [3000] * NUM_LAYERS,
        [1536] * NUM_LAYERS,
        # [768] * NUM_LAYERS,
        # [10] * NUM_LAYERS,
    ]
    loss_type = args.loss_type
    if args.kfac:
        loss_type = "kfac"
    print(f"Evaluating for loss_type: {loss_type}")
    for m_list in m_lists:
        reordered_weights = Path(f"weights/vit_b_16_reordered_{loss_type}.pth")
        if not reordered_weights.exists():
            raise FileNotFoundError(
                f"Expected reordered weights at {reordered_weights}. "
                "Run utils.weight_reorder first or provide the correct path."
            )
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


        model.load_state_dict(torch.load(reordered_weights))

        start = time.time()
        accuracy = evaluate_model(model, test_loader, device)
        end = time.time()

        print(f"last layer hdim ={m_list[-1]}: Accuracy = {accuracy}%")
        print(f"last layer hdim ={m_list[-1]}: Time = {end - start}")
    

    
    print(f"Evaluating without reordering")
    for m_list in m_lists:
        baseline_weights = DEFAULT_WEIGHTS
        if not baseline_weights.exists():
            raise FileNotFoundError(
                f"Expected baseline weights at {baseline_weights}. "
                "Export them via utils.weight_init or adjust the path."
            )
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


        model.load_state_dict(torch.load(baseline_weights))

        start = time.time()
        accuracy = evaluate_model(model, test_loader, device)
        end = time.time()

        print(f"last layer hdim ={m_list[-1]}: Accuracy = {accuracy}%")
        print(f"last layer hdim ={m_list[-1]}: Time = {end - start}")


if __name__ == "__main__":
    main()
