import argparse
from pathlib import Path
from typing import List

import torch

from models.vit_b_16 import VisionTransformer
from utils.settings import DEFAULT_WEIGHTS

def permute_weights_based_on_loss(loss_type: str, model: VisionTransformer) -> VisionTransformer:
    loss_dict = torch.load(f"losses/losses_{loss_type}.pth")
    for layer in range(12): 
        # print(f"Processing layer {layer}")
        joint_losses = loss_dict[f"FF_{layer}"]['joint']
        
        # Calculate the mean losses and get indices for sorting
        _, permutation = torch.sort(joint_losses, descending=True)
        encoder_layer = model.encoder.layers[layer]

        # Permute the weights and biases for linear1
        linear1_weight = encoder_layer.mlp.linear1.weight.data
        linear1_bias = encoder_layer.mlp.linear1.bias.data

        encoder_layer.mlp.linear1.weight.data = linear1_weight[permutation, :]
        encoder_layer.mlp.linear1.bias.data = linear1_bias[permutation]

        linear2_weight = encoder_layer.mlp.linear2.weight.data
        encoder_layer.mlp.linear2.weight.data = linear2_weight[:, permutation]

    return model

argparser = argparse.ArgumentParser()
argparser.add_argument("--kfac", action="store_true")
argparser.add_argument(
    "--loss-type",
    choices=["mag", "grad", "kfac"],
    default="mag",
    help="Importance metric used to create the permutation (default: mag for activation magnitude).",
)
argparser.add_argument(
    "--weights",
    type=str,
    default=str(DEFAULT_WEIGHTS),
    help="Path to the baseline weights to reorder.",
)
args = argparser.parse_args()

if __name__ == "__main__":
    model = VisionTransformer(
        image_size=224, patch_size=16, hidden_dim=768,
        num_heads=12, num_layers=12, mlp_dim=3072,
        num_classes=1000, dropout=0.0
    )

    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise FileNotFoundError(f"Expected weights at {weights_path}")

    model.load_state_dict(torch.load(weights_path, map_location="cpu"))

    loss_type = args.loss_type
    if args.kfac:
        loss_type = "kfac"
    print(f"Reordering weights based on {loss_type} losses")
    reordered_model = permute_weights_based_on_loss(loss_type, model)
    # Save the reordered weights
    torch.save(reordered_model.state_dict(), f"weights/vit_b_16_reordered_{loss_type}.pth")
