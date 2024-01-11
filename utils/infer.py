from models.ViT import ViT
from models.vit_b_16 import VisionTransformer
import torch

v = ViT(
    image_size=256,
    patch_size=32,
    num_classes=1000,
    dim=1024,
    depth=6,
    heads=16,
    mlp_dim=3072,
    dropout=0.1,
    emb_dropout=0.1,
    embedding_list=[128, 256, 512, 1024, 2048, 4096],
)

# Create a VisionTransformer instance
vit_model = VisionTransformer(
    image_size=256,
    patch_size=16,
    # num_channels=3,
    hidden_dim=768,
    num_heads=12,
    num_layers=12,
    mlp_dim=3072,
    num_classes=1000,
    dropout=0.0,
    m_list=[3072, 1536, 768, 384, 3072, 1536, 768, 384, 3072, 1536, 768, 384],
)


if __name__ == "__main__":
    # Example input tensor (batch size, channels, height, width)
    input_tensor = torch.randn(1, 3, 256, 256)

    # Forward pass
    output = vit_model(input_tensor)
    print(output.shape)  # Expected shape: [1, 1000]
