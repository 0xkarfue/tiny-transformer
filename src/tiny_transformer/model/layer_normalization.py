import torch
from torch import nn


class LayerNormalization(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()

        self.d_model = d_model
        self.eps = eps

        # Learnable scale and bias parameters.
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Calculate mean across the feature dimension.
        mean = x.mean(dim=-1, keepdim=True)

        # calculate variance across the feature dimension.
        variance = ((x - mean) ** 2).mean(dim=-1, keepdim=True)

        # Normalize the input.
        normalized = (x - mean) / torch.sqrt(variance + self.eps)

        # apply learnable scale and bias.
        output = self.gamma * normalized + self.beta

        return output
