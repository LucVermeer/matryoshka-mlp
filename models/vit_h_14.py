# Import vit h 14 from torchvision
from torchvision.models import vit_h_14, ViT_H_14_Weights
from utils.weight_init import compare_state_dicts, map_to_new_layer
from models.vit_b_16 import VisionTransformer
import torch


def init_vit_h_14():
    model = VisionTransformer(
        image_size = 224,
        patch_size = 14,
        num_layers = 32,
        num_heads = 16,
        hidden_dim = 1280,
        mlp_dim = 5120,
        num_classes = 1000,
        dropout = 0.0,
    )
    return model

if __name__ == "__main__":
    # print("Loading model")
    model = vit_h_14()
    model.load_state_dict(torch.load("weights/vit_h_14.pth"))
    # # save the model weights
    # torch.save(model.state_dict(), "weights/vit_h_14.pth")

    matryoshka_vit = init_vit_h_14()
    matryoshka_vit.load_state_dict(torch.load("weights/vit_h_14.pth"), strict=False)

    pretrained_state_dict = model.state_dict()
    matryoshka_state_dict = matryoshka_vit.state_dict()

    compare_state_dicts(pretrained_state_dict, matryoshka_state_dict)
    matryoshka_state_dict = map_to_new_layer(pretrained_state_dict, matryoshka_state_dict)

    torch.save(matryoshka_state_dict, "weights/vit_h_14_mat.pth")
