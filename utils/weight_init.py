import torch
from torchvision.models import ViT_B_16_Weights, vit_b_16
from models.vit_b_16 import VisionTransformer


def compare_state_dicts(pretrained_dict, custom_dict):
    for key in pretrained_dict.keys():
        if key in custom_dict:
            if torch.equal(pretrained_dict[key], custom_dict[key]):
                print(f"Layer {key}: Weights copied successfully")
            else:
                print(f"Layer {key}: Weights differ")
        else:
            print(f"Layer {key}: Not found in custom model")

    for key in custom_dict.keys():
        if key not in pretrained_dict:
            print(f"Layer {key}: Unique to custom model")


def try_new_key(pretrained_dict, custom_dict):
    for key in pretrained_dict.keys():
        if key not in custom_dict:
            new_key = map_key(key)
            if new_key in custom_dict:
                print(
                    f"Layer {key}: Not found in custom model, but {new_key} exists, copying weights to {new_key}"
                )
                custom_dict[new_key] = pretrained_dict[key]
            else:
                print(
                    f"XXX - Layer {key}: Not found in custom model, and {new_key} does not exist"
                )
    return custom_dict


def map_key(old_name):
    # Split the name into parts
    parts = old_name.split(".")

    # Check if the name fits the expected pattern
    if len(parts) > 4 and parts[2].startswith("encoder_layer_") and parts[3] == "mlp":
        # Map '0' to 'linear1' and '1' to 'linear2'
        if parts[4] == "0":
            parts[4] = "linear1"
        elif parts[4] == "3":
            parts[4] = "linear2"

    # Join the parts back into a string
    new_name = ".".join(parts)
    return new_name


if __name__ == "__main__":
    pretrained_model = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
    # print(pretrained_model)
    matryoshka_vit = VisionTransformer(
        image_size=224,
        patch_size=16,
        hidden_dim=768,
        num_heads=12,
        num_layers=12,
        mlp_dim=3072,
        num_classes=1000,
        m_list=[
            3072,
            1536,
            768,
            384,
            3072,
            1536,
            768,
            384,
            3072,
            1536,
            768,
            384,
        ],
    )
    # Inject the pretrained weights into the custom model
    # Load weights into compatible layers
    matryoshka_vit.load_state_dict(pretrained_model.state_dict(), strict=False)
    pretrained_state_dict = pretrained_model.state_dict()
    matryoshka_state_dict = matryoshka_vit.state_dict()

    # for key1, key2 in zip(pretrained_state_dict.keys(), matryoshka_state_dict.keys()):
    #     print(key1, "----", key2)

    compare_state_dicts(pretrained_state_dict, matryoshka_state_dict)
    matryoshka_state_dict = try_new_key(pretrained_state_dict, matryoshka_state_dict)

    # Save the new state dict
    torch.save(matryoshka_state_dict, "weights/vit_b_16_mat.pth")

    # compare_state_dicts(pretrained_state_dict, matryoshka_state_dict)
