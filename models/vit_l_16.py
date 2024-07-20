# Import vit h 14 from torchvision
from torchvision.models import vit_l_16, ViT_L_16_Weights
from utils.weight_init import compare_state_dicts, map_to_new_layer
from models.vit_b_16 import VisionTransformer
import torch

import math
from collections import OrderedDict
from functools import partial
from typing import Any, Callable, Dict, List, NamedTuple, Optional
import torch.nn as nn


def init_vit_l_16():
    model = VisionTransformer(
        image_size =224,
        patch_size=16,
        num_layers=24,
        num_heads=16,
        hidden_dim=1024,
        mlp_dim=4096,
        num_classes = 1000,
        dropout = 0.0,
    )
    model.load_state_dict(torch.load("weights/vit_l_16_mat.pth"))
    return model

if __name__ == "__main__":
    # print("Loading model")
    # model = vit_h_14()
    l16_model = vit_l_16(weights='DEFAULT', progress=True)
    # print("Interpolating embeddings")
    # interpolated_state_dict = interpolate_embeddings(224, 14, h14_model.state_dict())

    # torch.save(interpolated_state_dict, "weights/vit_h_14_interpolated.pth")
    # # save the model weights
    # torch.save(model.state_dict(), "weights/vit_h_14.pth")

    matryoshka_vit = init_vit_l_16()
    matryoshka_vit.load_state_dict(l16_model.state_dict(), strict=False)
    matryoshka_state_dict = matryoshka_vit.state_dict()

    compare_state_dicts(l16_model.state_dict(), matryoshka_state_dict)
    matryoshka_state_dict = map_to_new_layer(l16_model.state_dict(), matryoshka_state_dict)

    torch.save(matryoshka_state_dict, "weights/vit_l_16_mat.pth")
