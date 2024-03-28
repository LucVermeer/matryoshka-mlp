import torch
import os
from models.vit_b_16 import VisionTransformer

def permute_weights_based_on_loss(losses_folder, model):
    for layer in range(12):  # Assuming 12 layers as per the VisionTransformer model initialization
        # Load the loss files for the current layer
        row_loss_file = f"losses{losses_folder}/row_loss_layer_{layer}.pt"
        column_loss_file = f"losses{losses_folder}/column_loss_layer_{layer}.pt"
        
        # Load the losses
        row_losses = torch.load(row_loss_file)
        column_losses = torch.load(column_loss_file)
        
        # Calculate the mean losses and get indices for sorting
        _, row_indices = torch.sort(row_losses)
        _, column_indices = torch.sort(column_losses)
        
        # Permute the weights and biases of linear1 based on row losses
        weight_linear1_path = f"encoder.layers.encoder_layer_{layer}.mlp.linear1.weight"
        bias_linear1_path = f"encoder.layers.encoder_layer_{layer}.mlp.linear1.bias"
        weight_linear1 = get_deep_attr(model, weight_linear1_path)
        bias_linear1 = get_deep_attr(model, bias_linear1_path)
        
        # Permute rows of linear1's weight and the bias accordingly
        permuted_weights_linear1 = weight_linear1[row_indices]
        permuted_bias_linear1 = bias_linear1[row_indices]
        
        # Update model's linear1 layer
        setattr_deep(model, weight_linear1_path, permuted_weights_linear1)
        setattr_deep(model, bias_linear1_path, permuted_bias_linear1)
        
        # Permute the columns of linear2's weight based on column losses
        weight_linear2_path = f"encoder.layers.encoder_layer_{layer}.mlp.linear2.weight"
        weight_linear2 = get_deep_attr(model, weight_linear2_path)
        
        # Permute columns of linear2's weight
        permuted_weights_linear2 = weight_linear2[:, column_indices]
        
        # Update model's linear2 layer
        setattr_deep(model, weight_linear2_path, permuted_weights_linear2)

def get_deep_attr(obj, attr_path):
    for attr in attr_path.split("."):
        obj = getattr(obj, attr)
    return obj

def setattr_deep(obj, attr_path, value):
    attrs = attr_path.split(".")
    for attr in attrs[:-1]:
        obj = getattr(obj, attr)
    setattr(obj, attrs[-1], value)

if __name__ == "__main__":
    # Initialize your model here
    model = VisionTransformer(
        image_size=224, patch_size=16, hidden_dim=768,
        num_heads=12, num_layers=12, mlp_dim=3072,
        num_classes=1000, dropout=0.0
    )

    model.load_state_dict(torch.load("weights/vit_b_16_mat.pth"))

    
    losses_folder = "/kfac"
    permute_weights_based_on_loss(losses_folder, model)
