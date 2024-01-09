from torch import nn


# class FeedForward(nn.Module):
#     def __init__(self, dim, hidden_dim, dropout=0.0):
#         super().__init__()
#         self.net = nn.Sequential(
#             nn.LayerNorm(dim),
#             nn.Linear(dim, hidden_dim),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(hidden_dim, dim),
#             nn.Dropout(dropout),
#         )

#     def forward(self, x):
#         return self.net(x)


class MatryoshkaLayer(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.0, m=None):
        self.m = m if not None else hidden_dim
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            # Slice linear layer embedding to m
            nn.Linear(dim, hidden_dim, bias=False),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim, bias=False),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)
