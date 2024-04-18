import torch
import os
from models.vit_b_16 import VisionTransformer

def permute_weights_based_on_loss(losses_folder, model):
    for layer in range(12): 
        print(f"Processing layer {layer}")
        # Load the loss files for the current layer
        row_loss_file = f"losses{losses_folder}/row_loss_layer_{layer}.pt"
        column_loss_file = f"losses{losses_folder}/column_loss_layer_{layer}.pt"
        
        # Load the losses
        row_losses = torch.load(row_loss_file)
        column_losses = torch.load(column_loss_file)

        row_losses = torch.mean(row_losses, dim=1)
        column_losses = torch.mean(column_losses, dim=1)

        joint_losses = row_losses + column_losses
        
        # Calculate the mean losses and get indices for sorting
        _, permutation = torch.sort(joint_losses)
        
        
        encoder_layer = model.encoder.layers[layer]

        # Permute the weights and biases for linear1
        linear1_weight = encoder_layer.mlp.linear1.weight.data
        linear1_bias = encoder_layer.mlp.linear1.bias.data

        encoder_layer.mlp.linear1.weight.data = linear1_weight[permutation, :]
        encoder_layer.mlp.linear1.bias.data = linear1_bias[permutation]


        linear2_weight = encoder_layer.mlp.linear2.weight.data
        encoder_layer.mlp.linear2.weight.data = linear2_weight[:, permutation]

    return model


if __name__ == "__main__":
    model = VisionTransformer(
        image_size=224, patch_size=16, hidden_dim=768,
        num_heads=12, num_layers=12, mlp_dim=3072,
        num_classes=1000, dropout=0.0
    )

    model.load_state_dict(torch.load("weights/vit_b_16_mat.pth"))

    
    losses_folder = "/kfac"
    reordered_model = permute_weights_based_on_loss(losses_folder, model)
    # Save the reordered weights
    torch.save(reordered_model.state_dict(), "weights/vit_b_16_reordered_kfac.pth")
