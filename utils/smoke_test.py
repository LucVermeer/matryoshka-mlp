import argparse
import torch

from models.vit_b_16 import VisionTransformer
from utils.data import IMAGE_SIZE, NUM_LAYERS, load_dummy_data


def evaluate(model, loader, device, max_batches=2):
    model.eval()
    correct_top1 = 0
    correct_top5 = 0
    total = 0

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(loader):
            if batch_idx >= max_batches:
                break
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, top5_preds = torch.topk(outputs.data, k=5, dim=1)
            correct_top1 += (top5_preds[:, 0] == labels).sum().item()
            correct_top5 += (top5_preds == labels.view(-1, 1)).sum().item()
            total += labels.size(0)

    return {
        "top1": 100 * correct_top1 / total,
        "top5": 100 * correct_top5 / total,
        "samples": total,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Lightweight smoke test on synthetic data to verify the pipeline runs end-to-end."
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Optional path to a weight file (e.g., weights/vit_b_16_mat.pth).",
    )
    parser.add_argument(
        "--batch-size", type=int, default=4, help="Batch size for the dummy data loader."
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=2,
        help="Number of batches to run for the smoke test (kept tiny by default).",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = VisionTransformer(
        image_size=IMAGE_SIZE,
        patch_size=16,
        hidden_dim=768,
        num_heads=12,
        num_layers=NUM_LAYERS,
        mlp_dim=3072,
        num_classes=1000,
        dropout=0.0,
    ).to(device)

    if args.weights:
        state_dict = torch.load(args.weights, map_location=device)
        model.load_state_dict(state_dict)

    loader = load_dummy_data(
        image_size=IMAGE_SIZE, num_classes=1000, subset_percent=0.01, batch_size=args.batch_size
    )

    metrics = evaluate(model, loader, device, max_batches=args.max_batches)
    print(
        f"Ran smoke test on {metrics['samples']} synthetic samples — "
        f"Top-1: {metrics['top1']:.2f}%, Top-5: {metrics['top5']:.2f}%."
    )


if __name__ == "__main__":
    main()
