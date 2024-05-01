import torch
import torch.nn as nn
from utils.collect_abs_output import collect_neuron_importance, process_layer_outputs
from utils.data import load_dummy_data, load_data
from models.vit_b_16 import VisionTransformer


DATA_PATH = "/scratch-nvme/ml-datasets/imagenet/ILSVRC/Data/CLS-LOC/val"
LABEL_PATH = "/scratch-nvme/ml-datasets/imagenet/ILSVRC/Annotations/CLS-LOC/val"
NUM_LAYERS = 12
IMAGE_SIZE = 224
CLASSES_FILE = "/scratch-nvme/ml-datasets/imagenet/LOC_synset_mapping.txt"
BATCH_SIZE = 64


def reorder_weights(model, permutation_dict):
    """
    Reorder the weights of a model according to the neuron importance.
    :param model: The model to reorder.
    :param neuron_importance: A dictionary of neuron importance values.
    :return: The reordered model.
    """

    # encoder.layers.encoder_layer_11.mlp.linear1.weight
    # encoder.layers.encoder_layer_11.mlp.linear1.bias
    # encoder.layers.encoder_layer_11.mlp.linear2.weight
    # encoder.layers.encoder_layer_11.mlp.linear2.bias
    with torch.no_grad():
        for layer_idx, permutation in permutation_dict.items():
            # Assuming 'encoder.layers' is a module list or similar iterable of encoder layers
            encoder_layer = model.encoder.layers[layer_idx]

            # Permute the weights and biases for linear1
            linear1_weight = encoder_layer.mlp.linear1.weight.data
            linear1_bias = encoder_layer.mlp.linear1.bias.data

            encoder_layer.mlp.linear1.weight.data = linear1_weight[permutation, :]
            encoder_layer.mlp.linear1.bias.data = linear1_bias[permutation]

            # For linear2, we permute the rows of the weight matrix, as it's the output of linear1
            linear2_weight = encoder_layer.mlp.linear2.weight.data
            encoder_layer.mlp.linear2.weight.data = linear2_weight[:, permutation]

            # No need to permute linear2's bias as it's independent of the input neurons' order

    return model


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
        collect_abs_outputs=True,
    ).to(device)

    model.load_state_dict(torch.load("weights/vit_b_16_mat.pth"))
    model.eval()

    neuron_importance = collect_neuron_importance(model, test_loader, device)
    
    permutation_dict = {}
    for layer_idx, layer_outputs in neuron_importance.items():
        top_scores, top_stds = process_layer_outputs(layer_outputs, n_neurons=3072)
        permutation_dict[layer_idx] = top_scores.argsort().tolist()

    # Save the permutation dictionary
    torch.save(permutation_dict, "weights/permutation_dict.pth")

    model = reorder_weights(model, permutation_dict)
    torch.save(model.state_dict(), "weights/vit_b_16_mat_reordered.pth")
