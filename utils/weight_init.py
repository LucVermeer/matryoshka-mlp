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
