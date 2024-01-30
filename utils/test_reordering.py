import torch
from models.vit_b_16 import VisionTransformer

DATA_PATH = "/scratch-nvme/ml-datasets/imagenet/ILSVRC/Data/CLS-LOC/val"
LABEL_PATH = "/scratch-nvme/ml-datasets/imagenet/ILSVRC/Annotations/CLS-LOC/val"
NUM_LAYERS = 12
IMAGE_SIZE = 224
CLASSES_FILE = "/scratch-nvme/ml-datasets/imagenet/LOC_synset_mapping.txt"
BATCH_SIZE = 64


def compare_model_outputs(model_original, model_reordered, device):
    # Generate a random input tensor
    random_input = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE).to(device)

    # Forward the random input through the original model
    output_original = model_original(random_input)

    # Forward the same random input through the reordered model
    output_reordered = model_reordered(random_input)

    # Compare the outputs first 10 elements of the output
    print(f"Original output: {output_original[0, :10]}")
    print(f"Reordered output: {output_reordered[0, :10]}")
    print(f"Outputs are equal: {torch.allclose(output_original, output_reordered)}")
    same = 0
    for i in range(1000):
        if torch.allclose(output_original[0, i], output_reordered[0, i]):
            same += 1
        else:
            print(f"Element {i} is different")
            print(f"Original: {output_original[0, i]}")
            print(f"Reordered: {output_reordered[0, i]}")
    print(f"Same: {same}")


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load the original model
    model_original = VisionTransformer(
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
    model_original.load_state_dict(torch.load("weights/vit_b_16_mat.pth"))
    model_original.eval()

    # Load the reordered model
    model_reordered = VisionTransformer(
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
    model_reordered.load_state_dict(torch.load("weights/vit_b_16_mat_reordered.pth"))
    model_reordered.eval()

    # Compare outputs of the original and reordered models
    compare_model_outputs(model_original, model_reordered, device)
