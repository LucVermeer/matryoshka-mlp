from operator import index

from torch import nn
from torch.nn import functional as F


class SlicedLinear(nn.Linear):
    def __init__(self, in_features, out_features, slice_output):
        super().__init__(in_features, out_features)
        self.slice_output = slice_output
        self.width = out_features if slice_output else in_features

    def forward(self, inputs):
        if self.slice_output:
            return F.linear(inputs, self.weight[:self.width], self.bias[:self.width])
        return F.linear(inputs, self.weight[:, :self.width], self.bias)


class MatryoshkaLayer(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.linear1 = SlicedLinear(dim, hidden_dim, slice_output=True)
        self.linear2 = SlicedLinear(hidden_dim, dim, slice_output=False)
        self.gelu = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.m = hidden_dim

    def checked_width(self, width):
        capacity = self.linear1.out_features
        width = capacity if width is None else index(width)
        if not 0 <= width <= capacity:
            raise ValueError(f"MLP width must be between 0 and {capacity}, got {width}")
        return width

    def set_width(self, width):
        self.m = self.checked_width(width)
        self.linear1.width = self.m
        self.linear2.width = self.m

    def forward(self, inputs):
        hidden = self.dropout(self.gelu(self.linear1(inputs)))
        return self.dropout(self.linear2(hidden))
