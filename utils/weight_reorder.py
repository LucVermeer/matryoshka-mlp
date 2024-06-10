import torch
import os
from models.vit_b_16 import VisionTransformer
import argparse

def permute_weights_based_on_loss(loss_dict, model, descending=True):
    for layer in range(12): 
        # print(f"Processing layer {layer}")
        joint_losses = loss_dict[f"FF_{layer}"]['joint']
        
        # Calculate the mean losses and get indices for sorting
        _, permutation = torch.sort(joint_losses, descending=descending)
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
args = argparser.parse_args()

def get_randomly_ordered_weights():
    model = VisionTransformer(
        image_size=224, patch_size=16, hidden_dim=768,
        num_heads=12, num_layers=12, mlp_dim=3072,
        num_classes=1000, dropout=0.0
    )

    # Load the pre-trained weights
    model.load_state_dict(torch.load("weights/vit_b_16_mat.pth"))

    # Shuffle the weights and biases of each layer in the model
    for layer in model.encoder.layers:
        # Shuffle weights and biases for linear1
        perm = torch.randperm(layer.mlp.linear1.weight.data.size(0))
        layer.mlp.linear1.weight.data = layer.mlp.linear1.weight.data[perm, :]
        layer.mlp.linear1.bias.data = layer.mlp.linear1.bias.data[perm]

        # Adjust the weights of linear2 to match the new order of linear1
        layer.mlp.linear2.weight.data = layer.mlp.linear2.weight.data[:, perm]

    # Return the modified model
    return model

if __name__ == "__main__":
    model = VisionTransformer(
        image_size=224, patch_size=16, hidden_dim=768,
        num_heads=12, num_layers=12, mlp_dim=3072,
        num_classes=1000, dropout=0.0
    )

    model.load_state_dict(torch.load("weights/vit_b_16_mat.pth"))

    # if args.kfac:
    #     loss_type = "kfac"
    # print(f"Reordering weights based on {loss_type} losses")

    # for samples in [1, 10, 100, 1000, 10000]:
    #     loss_dict = torch.load(f"losses/{loss_type}_{str(samples)}_samples.pth")
    #     reordered_model = permute_weights_based_on_loss(loss_dict, model)
    #     # Save the reordered weights
    #     torch.save(reordered_model.state_dict(), f"weights/vit_b_16_reordered_{loss_type}_{str(samples)}_samples.pth")
    randomized_model = get_randomly_ordered_weights()
    # torch.save(randomized_model.state_dict(), "weights/vit_b_16_randomized.pth")