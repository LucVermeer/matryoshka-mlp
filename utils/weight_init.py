"""Export torchvision ViT-B/16 weights for the sliceable model."""

import argparse
from pathlib import Path

import torch
from torchvision.models import ViT_B_16_Weights

from models.vit_b_16 import vit_b_16


DEFAULT_WEIGHTS = Path("weights/vit_b_16_mat.pth")


def map_key(name):
    parts = name.split(".")
    if len(parts) > 4 and parts[2].startswith("encoder_layer_") and parts[3] == "mlp":
        if parts[4] in ("0", "linear_1"):
            parts[4] = "linear1"
        elif parts[4] in ("3", "linear_2"):
            parts[4] = "linear2"
    return ".".join(parts)


def load_vit_b_16(checkpoint, device):
    model = vit_b_16()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.eval().to(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_WEIGHTS)
    args = parser.parse_args()
    source = ViT_B_16_Weights.IMAGENET1K_V1.get_state_dict(progress=True, check_hash=True, map_location="cpu")
    mapped = {map_key(name): tensor for name, tensor in source.items()}
    with torch.device("meta"):
        model = vit_b_16()
    model.load_state_dict(mapped, strict=True, assign=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(mapped, args.output)
    print(f"Saved converted weights to {args.output}")


if __name__ == "__main__":
    main()
