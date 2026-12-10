"""Torchvision-compatible Vision Transformer with sliceable MLPs."""

import math
from collections import OrderedDict

import torch
from torch import nn

from models.matryoshka_layer import MatryoshkaLayer


class EncoderBlock(nn.Module):
    def __init__(self, num_heads, hidden_dim, mlp_dim, dropout, attention_dropout):
        super().__init__()
        self.ln_1 = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.self_attention = nn.MultiheadAttention(hidden_dim, num_heads, dropout=attention_dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.ln_2 = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.mlp = MatryoshkaLayer(hidden_dim, mlp_dim, dropout)

    def forward(self, image_tokens):
        normalized = self.ln_1(image_tokens)
        attended, _ = self.self_attention(normalized, normalized, normalized, need_weights=False)
        residual = image_tokens + self.dropout(attended)
        return residual + self.mlp(self.ln_2(residual))


class Encoder(nn.Module):
    def __init__(self, tokens, num_layers, num_heads, hidden_dim, mlp_dim, dropout, attention_dropout):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.empty(1, tokens, hidden_dim).normal_(std=0.02))
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.Sequential(OrderedDict(
            (f"encoder_layer_{layer}", EncoderBlock(num_heads, hidden_dim, mlp_dim, dropout, attention_dropout))
            for layer in range(num_layers)
        ))
        self.ln = nn.LayerNorm(hidden_dim, eps=1e-6)

    def forward(self, tokens):
        return self.ln(self.layers(self.dropout(tokens + self.pos_embedding)))


class VisionTransformer(nn.Module):
    def __init__(self, image_size, patch_size, num_layers, num_heads, hidden_dim, mlp_dim,
                 dropout=0.0, attention_dropout=0.0, num_classes=1000):
        super().__init__()
        if image_size % patch_size:
            raise ValueError("Image size must be divisible by the patch size")
        self.image_size = image_size
        self.conv_proj = nn.Conv2d(3, hidden_dim, kernel_size=patch_size, stride=patch_size)
        self.class_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        tokens = (image_size // patch_size) ** 2 + 1
        self.encoder = Encoder(tokens, num_layers, num_heads, hidden_dim, mlp_dim, dropout, attention_dropout)
        self.heads = nn.Sequential(OrderedDict(head=nn.Linear(hidden_dim, num_classes)))

        nn.init.trunc_normal_(self.conv_proj.weight, std=math.sqrt(1 / (3 * patch_size**2)))
        nn.init.zeros_(self.conv_proj.bias)
        nn.init.zeros_(self.heads.head.weight)
        nn.init.zeros_(self.heads.head.bias)

    def forward(self, images):
        torch._assert(images.shape[-2] == self.image_size, "Incorrect image height")
        torch._assert(images.shape[-1] == self.image_size, "Incorrect image width")
        patches = self.conv_proj(images).flatten(2).transpose(1, 2)
        class_tokens = self.class_token.expand(images.shape[0], -1, -1)
        encoded = self.encoder(torch.cat((class_tokens, patches), dim=1))
        return self.heads(encoded[:, 0])

    def update_m_list(self, widths):
        mlps = [layer.mlp for layer in self.encoder.layers]
        if len(widths) != len(mlps):
            raise ValueError(f"Expected {len(mlps)} MLP widths, got {len(widths)}")
        checked = [mlp.checked_width(width) for mlp, width in zip(mlps, widths)]
        for mlp, width in zip(mlps, checked):
            mlp.set_width(width)


def vit_b_16():
    return VisionTransformer(224, 16, 12, 12, 768, 3072)
