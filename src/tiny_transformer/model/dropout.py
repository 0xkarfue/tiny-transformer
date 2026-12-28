import torch
from torch import nn


class Dropout(nn.Module):
    def __init__(self, p: float = 0.1):
        super().__init__()

        if not 0.0 <= p < 1.0:
            raise ValueError("Dropout probability must be between 0 and 1")

        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Dropout is disabled during evaluation.
        if not self.training or self.p == 0.0:
            return x

        mask = torch.rand_like(x) >= self.p

        output = x * mask / (1.0 - self.p)

        return output
