import torch.nn as nn
import torch.nn.functional as F
import torch


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class SlicedLinear(nn.Linear):
    def __init__(self, in_features, out_features, mode='row', bias=True, slice_dim=None):
        super(SlicedLinear, self).__init__(in_features, out_features, bias=bias)
        self.slice_dim = slice_dim
        self.mode = mode

    def forward(self, input):
        if self.slice_dim is not None:
            if self.mode == 'row':
                weight = self.weight[:, : self.slice_dim]
                bias = self.bias
            else:
                weight = self.weight[: self.slice_dim]
                bias = self.bias[: self.slice_dim] if self.bias is not None else None
        else:
            weight = self.weight
            bias = self.bias
        return F.linear(input, weight, bias)


# Matryoshka Layer with slicing
class MatryoshkaLayer(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.0, m=None):
        super().__init__()
        self.m = m if m is not None else hidden_dim
        self.linear1 = SlicedLinear(dim, hidden_dim, bias=True, slice_dim=m, mode='column')
        self.linear2 = SlicedLinear(hidden_dim, dim, bias=True, slice_dim=m, mode='row')
        self.gelu = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.first = True

    def forward(self, x):
        # The forward pass now invokes the overridden forward method of SlicedLinear
        x = self.linear1(x)
        if self.first:
            # print("HIDDEN DIM = ", x.shape)
            self.first = False
        x = self.gelu(x)
        x = self.dropout(x)
        x = self.linear2(x)
        x = self.dropout(x)
        return x

    def get_absolute_output(self, x):
        return torch.abs(self.gelu(F.linear(x, self.linear1.weight, self.linear1.bias)))
