import torch
import torch.nn as nn
from utils.collect_abs_outputs import collect_neuron_importance

def reorder_weights(model, neuron_importance):
    """
    Reorder the weights of a model according to the neuron importance.
    :param model: The model to reorder.
    :param neuron_importance: A dictionary of neuron importance values.
    :return: The reordered model.
    """


if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_loader = load_data(IMAGE_SIZE, classes_file=CLASSES_FILE, subset_percent=0.01)
    # test_loader = load_dummy_data(IMAGE_SIZE, num_classes=1000)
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
    print(neuron_importance)