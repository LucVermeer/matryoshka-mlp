import logging
import torch
from torchvision.models import vit_b_16, ViT_B_16_Weights
from models.vit_b_16 import VisionTransformer


# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def compare_state_dicts(pretrained_dict: dict, custom_dict: dict) -> None:
    """
    Compare the weights of a pretrained model dictionary with a custom model dictionary.

    Args:
        pretrained_dict (dict): Dictionary containing weights of the pretrained model.
        custom_dict (dict): Dictionary containing weights of the custom model.
    """
    for key in pretrained_dict.keys():
        if key in custom_dict:
            if torch.equal(pretrained_dict[key], custom_dict[key]):
                logging.info(f"Layer {key}: Weights copied successfully")
            else:
                logging.warning(f"Layer {key}: Weights differ")
        else:
            logging.error(f"Layer {key}: Not found in custom model")

    for key in custom_dict.keys():
        if key not in pretrained_dict:
            logging.info(f"Layer {key}: Unique to custom model")


def map_to_new_layer(pretrained_dict: dict, custom_dict: dict) -> dict:
    """
    Map the layers of the pretrained model to the custom model and copy weights if applicable.

    Args:
        pretrained_dict (dict): Dictionary containing weights of the pretrained model.
        custom_dict (dict): Dictionary containing weights of the custom model.

    Returns:
        dict: Updated custom model dictionary with mapped weights.
    """
    logging.info("Mapping custom layers...")
    for key in pretrained_dict.keys():
        if key not in custom_dict:
            new_key = map_key(key)
            if new_key in custom_dict:
                logging.info(f"Layer {key}: mapped to {new_key}, copying weights")
                custom_dict[new_key] = pretrained_dict[key]
            else:
                logging.warning(
                    f"Layer {key}: Not found in custom model, and {new_key} does not exist"
                )
    return custom_dict


def map_key(old_name: str) -> str:
    """
    Map the old layer name to the new layer name based on a predefined pattern.

    Args:
        old_name (str): The original name of the layer.

    Returns:
        str: The new mapped name of the layer.
    """
    parts = old_name.split(".")
    if len(parts) > 4 and parts[2].startswith("encoder_layer_") and parts[3] == "mlp":
        if parts[4] == "0":
            parts[4] = "linear1"
        elif parts[4] == "3":
            parts[4] = "linear2"

    new_name = ".".join(parts)
    return new_name


if __name__ == "__main__":
    try:
        pretrained_model = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
        matryoshka_vit = VisionTransformer(
            image_size=224,
            patch_size=16,
            hidden_dim=768,
            num_heads=12,
            num_layers=12,
            mlp_dim=3072,
            num_classes=1000,
            m_list=[3072, 1536, 768, 384, 3072, 1536, 768, 384, 3072, 1536, 768, 384],
        )

        matryoshka_vit.load_state_dict(pretrained_model.state_dict(), strict=False)
        pretrained_state_dict = pretrained_model.state_dict()
        matryoshka_state_dict = matryoshka_vit.state_dict()

        compare_state_dicts(pretrained_state_dict, matryoshka_state_dict)
        matryoshka_state_dict = map_to_new_layer(
            pretrained_state_dict, matryoshka_state_dict
        )

        torch.save(matryoshka_state_dict, "weights/vit_b_16_mat.pth")
    except Exception as e:
        logging.error(f"An error occurred: {e}")
