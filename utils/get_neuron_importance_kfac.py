import torch
import math
import numpy as np
import os
from models.vit_b_16 import VisionTransformer
from tqdm import tqdm


# Initialize the model with predefined configurations
def init_vit_model():
    NUM_LAYERS = 12
    IMAGE_SIZE = 224
    model = VisionTransformer(
        image_size=IMAGE_SIZE,
        patch_size=16,
        hidden_dim=768,
        num_heads=12,
        num_layers=NUM_LAYERS,
        mlp_dim=3072,
        num_classes=1000,
        dropout=0.0,
    )
    # Assuming the model weights path is correctly specified
    model.load_state_dict(
        torch.load("weights/vit_b_16_mat.pth", map_location=torch.device("cpu"))
    )
    return model


# Function to navigate to a deep attribute given a path
def get_deep_attr(obj, attr_path):
    for attr in attr_path.split("."):
        obj = getattr(obj, attr)
    return obj


# Hook registration functions
def register_hooks(model, layers):
    activation = {}
    gradients = {}

    def get_activation(name):
        def hook(model, input, output):
            activation[name] = input[0].detach()

        return hook

    def get_gradients(name):
        def hook(model, grad_input, grad_output):
            gradients[name] = grad_output[0].detach()

        return hook

    for layer in layers:
        layer_paths = [
            f"encoder.layers.encoder_layer_{layer}.mlp.linear1",
            f"encoder.layers.encoder_layer_{layer}.mlp.linear2",
        ]
        for path in layer_paths:
            layer = get_deep_attr(model, path)
            layer.register_forward_hook(get_activation(path))
            layer.register_full_backward_hook(get_gradients(path))

    return activation, gradients


# Compute the covariance matrices
def create_cov_matrices(activation, gradient):
    n = gradient.shape[0] * gradient.shape[1]
    gradient = torch.sum(gradient, dim=0)
    gradient = torch.sum(gradient, dim=0)
    gradient = gradient / math.sqrt(n)
    G = torch.outer(gradient, gradient)

    n = activation.shape[0] * activation.shape[1]
    activation = torch.sum(activation, dim=0)
    activation = torch.sum(activation, dim=0)
    activation = activation / math.sqrt(n)
    A = torch.outer(activation, activation)
    return G, A


# Compute the Optimal Brain Damage loss
def compute_obd_loss(G, A, theta, i, method="row"):
    if method == "row":
        loss = torch.matmul(theta[i], torch.matmul(A, theta[i].T)) / G[i, i]
    else:
        loss = torch.matmul(theta[:, i], torch.matmul(G, theta[:, i])) / A[i, i]
    return loss.item()


def load_or_initialize_loss_array(file_name, size):
    if os.path.exists(file_name):
        loss_array = torch.load(file_name)
    else:
        loss_array = torch.zeros(size)
    return loss_array


def save_loss_array(file_name, loss_array):
    torch.save(loss_array, file_name)


def calculate_obd_losses(model, layers, activation, gradients):
    for layer in layers:
        G1, A1 = create_cov_matrices(
            activation[f"encoder.layers.encoder_layer_{layer}.mlp.linear1"],
            gradients[f"encoder.layers.encoder_layer_{layer}.mlp.linear1"],
        )
        G2, A2 = create_cov_matrices(
            activation[f"encoder.layers.encoder_layer_{layer}.mlp.linear2"],
            gradients[f"encoder.layers.encoder_layer_{layer}.mlp.linear2"],
        )

        theta_linear1 = get_deep_attr(
            model, f"encoder.layers.encoder_layer_{layer}.mlp.linear1.weight"
        )
        theta_linear2 = get_deep_attr(
            model, f"encoder.layers.encoder_layer_{layer}.mlp.linear2.weight"
        )

        row_loss_file = f"losses/row_loss_layer_{layer}.pt"
        column_loss_file = f"losses/column_loss_layer_{layer}.pt"
        row_loss = load_or_initialize_loss_array(row_loss_file, len(theta_linear1))
        column_loss = load_or_initialize_loss_array(
            column_loss_file, len(theta_linear2[0])
        )

        # Calculate row losses
        for i in tqdm(
            range(len(theta_linear1)), desc=f"Calculating row losses for layer {layer}"
        ):
            if row_loss[i] == 0:
                loss = compute_obd_loss(G1, A1, theta_linear1, i, "row")
                row_loss[i] = loss

        # Calculate column losses
        for i in tqdm(
            range(len(theta_linear2[0])),
            desc=f"Calculating column losses for layer {layer}",
        ):
            if column_loss[i] == 0:
                loss = compute_obd_loss(G2, A2, theta_linear2, i, "column")
                column_loss[i] = loss

        save_loss_array(row_loss_file, row_loss)
        save_loss_array(column_loss_file, column_loss)


if __name__ == "__main__":
    model = init_vit_model()
    layers = list(range(12))  # Example: compute for layers 10 and 11
    activation, gradients = register_hooks(model, layers)

    input_tensor = torch.randn(64, 3, 224, 224)
    output = model(input_tensor)
    output.mean().backward()

    calculate_obd_losses(model, layers, activation, gradients)
