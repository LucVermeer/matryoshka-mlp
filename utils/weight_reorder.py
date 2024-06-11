import torch
import os
from models.vit_b_16 import VisionTransformer
import argparse
import copy

def permute_weights_based_on_loss(loss_dict, model, descending=True):
    model_copy = copy.deepcopy(model)
    for layer in range(12): 
        # print(f"Processing layer {layer}")
        joint_losses = loss_dict[f"FF_{layer}"]['joint']
        
        # Calculate the mean losses and get indices for sorting
        _, permutation = torch.sort(joint_losses, descending=descending)
        encoder_layer = model_copy.encoder.layers[layer]

        # Permute the weights and biases for linear1
        linear1_weight = encoder_layer.mlp.linear1.weight.data
        linear1_bias = encoder_layer.mlp.linear1.bias.data

        encoder_layer.mlp.linear1.weight.data = linear1_weight[permutation, :]
        encoder_layer.mlp.linear1.bias.data = linear1_bias[permutation]

        linear2_weight = encoder_layer.mlp.linear2.weight.data
        encoder_layer.mlp.linear2.weight.data = linear2_weight[:, permutation]

    return model_copy

argparser = argparse.ArgumentParser()
argparser.add_argument("--kfac", action="store_true")
args = argparser.parse_args()

def get_randomly_ordered_weights(model):
    model_copy = copy.deepcopy(model)
    with torch.no_grad():
        # Shuffle the weights and biases of each layer in the model
        for layer in model_copy.encoder.layers:
            # Shuffle weights and biases for linear1
            perm = torch.randperm(layer.mlp.linear1.weight.data.size(0))
            original_linear1_weight = layer.mlp.linear1.weight.data.clone()
            original_linear1_bias = layer.mlp.linear1.bias.data.clone()

            layer.mlp.linear1.weight.data = original_linear1_weight[perm, :]
            layer.mlp.linear1.bias.data = original_linear1_bias[perm]

            # Adjust the weights of linear2 to match the new order of linear1
            original_linear2_weight = layer.mlp.linear2.weight.data.clone()
            layer.mlp.linear2.weight.data = original_linear2_weight[:, perm]
            assert not torch.equal(original_linear1_weight[:20], layer.mlp.linear1.weight[:20])
            print("Within the function not equal")

    assert not torch.equal(model_copy.encoder.layers[0].mlp.linear1.weight.data, model.encoder.layers[0].mlp.linear1.weight.data), "In Function Permute error: Weights match after reordering."
    return model_copy

if __name__ == "__main__":
    model = VisionTransformer(
        image_size=224, patch_size=16, hidden_dim=768,
        num_heads=12, num_layers=12, mlp_dim=3072,
        num_classes=1000, dropout=0.0
    )

    model.load_state_dict(torch.load("weights/vit_b_16_mat.pth"))

    reordered_model = get_randomly_ordered_weights(model)
    assert not torch.equal(reordered_model.encoder.layers[0].mlp.linear1.weight.data, model.encoder.layers[0].mlp.linear1.weight.data), "Permute error: Weights match after reordering."
    


    # if args.kfac:
    #     loss_type = "kfac"
    # print(f"Reordering weights based on {loss_type} losses")

    # for samples in [1, 10, 100, 1000, 10000]:
    #     loss_dict = torch.load(f"losses/{loss_type}_{str(samples)}_samples.pth")
    #     reordered_model = get_randomly_ordered_weights(model)
    #     assert not torch.equal(reordered_model.encoder.layers[0].mlp.linear1.weight.data, model.encoder.layers[0].mlp.linear1.weight.data), "Permute error: Weights match after reordering."
    #     # Save the reordered weights
    #     torch.save(reordered_model.state_dict(), f"weights/vit_b_16_reordered_{loss_type}_{str(samples)}_samples.pth")