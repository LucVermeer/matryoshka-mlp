"""Goal of this file is to implement the K-FAC algorithm for the thesis.
The K-FAC algorithm is a second-order optimization algorithm that is used to train deep neural networks.
The algorithm is based on the Kronecker-factored approximation to the Fisher information matrix, which is the second derivative of the loss function with respect to the model parameters.
The Fisher information matrix is a measure of the amount of information that an observable random variable X carries about an unknown parameter θ of a distribution that models X.
We use this derivation to determine which rows and columns of the linear layers in the model are most important and which are not (and can be pruned).
"""

import torch
import torch.nn as nn
from utils.collect_abs_output import collect_neuron_importance, process_layer_outputs
from utils.data import load_dummy_data, load_data
from models.vit_b_16 import VisionTransformer
from typing import List


DATA_PATH = "/scratch-nvme/ml-datasets/imagenet/ILSVRC/Data/CLS-LOC/val"
LABEL_PATH = "/scratch-nvme/ml-datasets/imagenet/ILSVRC/Annotations/CLS-LOC/val"
NUM_LAYERS = 12
IMAGE_SIZE = 224
CLASSES_FILE = "/scratch-nvme/ml-datasets/imagenet/LOC_synset_mapping.txt"
BATCH_SIZE = 64
STEPS = 1


def hook_fn(
    module: nn.Module, grad_input: torch.Tensor, grad_output: torch.Tensor
) -> None:
    # Compute the Kronecker product between grad_output and grad_input[0] (the gradient w.r.t to the input of the layer)
    # Note: grad_input[0] contains the gradient w.r.t to the input features of the layer,
    # and grad_output contains the gradient w.r.t to the output of the layer.
    # For simplicity, we consider the first element of grad_output and grad_input
    grad_output_matrix = grad_output[0].detach().view(grad_output[0].shape[0], -1)
    grad_input_matrix = grad_input[0].detach().view(grad_input[0].shape[0], -1)
    kronecker_product = torch.bmm(
        grad_output_matrix.unsqueeze(2), grad_input_matrix.unsqueeze(1)
    )

    # Store the Kronecker product for later use or analysis
    module.kronecker_product = kronecker_product
    print("Hooked")


def register_hooks(
    model: nn.Module, layers_of_interest: List
) -> List[torch.utils.hooks.RemovableHandle]:
    """
    Registers backward hooks to capture gradients in layers of interest.
    """

    # Check if correct layers are selected and exist within the model
    for layer in layers_of_interest:
        if layer is None:
            raise ValueError("Layer not found in model")

    hook_handles = []

    for layer in layers_of_interest:
        # Register the hook
        handle = layer.register_full_backward_hook(hook_fn)
        hook_handles.append(handle)
    return hook_handles


# Custom function to accumulate Kronecker products
def accumulate_kronecker(layer, product):
    if layer not in kronecker_accumulator:
        kronecker_accumulator[layer] = product
    else:
        kronecker_accumulator[layer] += product


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # test_loader = load_data(IMAGE_SIZE, classes_file=CLASSES_FILE, subset_percent=0.01)
    test_loader = load_dummy_data(IMAGE_SIZE, num_classes=1000)
    model = VisionTransformer(
        image_size=IMAGE_SIZE,
        patch_size=16,
        hidden_dim=768,
        num_heads=12,
        num_layers=NUM_LAYERS,
        mlp_dim=3072,
        num_classes=1000,
        dropout=0.0,
        collect_abs_outputs=False,
    ).to(device)

    model.load_state_dict(torch.load("weights/vit_b_16_mat.pth"))
    # model.eval()
    model.train()

    layers_of_interest = [
        layer
        for i in range(NUM_LAYERS)
        for layer in (
            model.encoder.layers[i].mlp.linear1,
            model.encoder.layers[i].mlp.linear2,
        )
    ]

    hook_handles = register_hooks(model, layers_of_interest)

    # Initialize a dictionary to store the accumulated Kronecker products
    kronecker_accumulator = {}

    # Load your data
    test_loader = load_dummy_data(IMAGE_SIZE, num_classes=1000)

    # Define your loss function (e.g., cross-entropy for classification tasks)
    loss_function = nn.CrossEntropyLoss()

    # Loop over the dataset and perform forward and backward passes
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        # Zero the gradients (important for each iteration)
        model.zero_grad()

        # Forward pass
        outputs = model(inputs)

        # Calculate loss
        loss = loss_function(outputs, labels)

        # Backward pass
        loss.backward()

        # Accumulate Kronecker products
        for layer in layers_of_interest:
            accumulate_kronecker(layer, layer.kronecker_product)
        STEPS -= 1
        if STEPS == 0:
            break

    # Average the Kronecker products (after the loop)
    for layer, accumulator in kronecker_accumulator.items():
        kronecker_accumulator[layer] = accumulator / len(test_loader)

    # Analyze Kronecker products: Eigen Decomposition
    for layer, kronecker_product in kronecker_accumulator.items():
        eigenvalues, _ = torch.symeig(kronecker_product, eigenvectors=True)
        print(f"Layer: {layer}, Eigenvalues: {eigenvalues}")

    # Cleanup: Remove hooks after analysis
    for handle in hook_handles:
        handle.remove()
