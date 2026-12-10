"""Run the whole scoring and slicing path on synthetic CPU inputs."""

import torch

from models.vit_b_16 import VisionTransformer
from utils.kfac import score_kfac
from utils.pruning import global_widths, reorder_model


def main():
    torch.manual_seed(10)
    model = VisionTransformer(8, 4, 2, 2, 8, 10, num_classes=5).eval()
    with torch.no_grad():
        model.heads.head.weight.normal_(std=0.1)
    images = torch.randn(4, 3, 8, 8)
    labels = torch.tensor([0, 1, 2, 3])
    scores = score_kfac(model, [(images, labels)], "cpu")
    widths = global_widths(scores, keep=6)
    reorder_model(model, scores)
    model.update_m_list(widths)
    with torch.inference_mode():
        logits = model(images)
    assert logits.shape == (4, 5) and torch.isfinite(logits).all()
    print(f"CPU smoke test passed with MLP widths {widths}")


if __name__ == "__main__":
    main()
