import torch.nn as nn
import torch.nn.functional as F


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            # nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


# Matryoshka Layer with slicing
class MatryoshkaLayer(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.0, m=None):
        super().__init__()
        self.m = m if m is not None else hidden_dim

        # self.norm = nn.LayerNorm(dim)
        self.linear1 = nn.Linear(dim, hidden_dim, bias=True)
        self.linear2 = nn.Linear(hidden_dim, dim, bias=True)
        self.gelu = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x = self.norm(x)
        # print(self.m)
        # Apply first linear layer with sliced columns
        x = F.linear(x, self.linear1.weight[: self.m, :], self.linear1.bias[: self.m])
        x = self.dropout(self.gelu(x))
        # Apply second linear layer with sliced rows
        x = F.linear(x, self.linear2.weight[:, : self.m], self.linear2.bias)
        x = self.dropout(x)
        return x
