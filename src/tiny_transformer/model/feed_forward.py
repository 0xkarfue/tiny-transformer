import torch
from torch import nn


class PositionWiseFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()

        self.d_model = d_model
        self.d_ff = d_ff

        self.W1 = nn.Parameter(torch.empty(d_model, d_ff))

        self.b1 = nn.Parameter(torch.empty(d_ff))

        self.W2 = nn.Parameter(torch.empty(d_ff, d_model))

        self.b2 = nn.Parameter(torch.empty(d_model))

        nn.init.xavier_normal_(self.W1)
        nn.init.xavier_normal_(self.W2)

        nn.init.zeros_(self.b1)
        nn.init.zeros_(self.b2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = x @ self.W1 + self.b1

        hidden = torch.relu(hidden)

        output = hidden @ self.W2 + self.b2

        return output
