import math

import torch
from torch import nn


class ScaledDotProductAttention(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()

        self.d_model = d_model

        self.query = nn.Parameter(torch.empty(d_model, d_model))
        self.key = nn.Parameter(torch.empty(d_model, d_model))
        self.value = nn.Parameter(torch.empty(d_model, d_model))

        nn.init.xavier_normal_(self.query)
        nn.init.xavier_normal_(self.key)
        nn.init.xavier_normal_(self.value)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:

        query = x @ self.query
        key = x @ self.key
        value = x @ self.value

        scores = query @ key.transpose(-2, -1)

        scores = scores / math.sqrt(self.d_model)

        if mask is not None:
            # identify the position to block and change it to negative infinity as softmax gives 0 weight to postition of score -infinity.
            scores = scores.masked_fill(mask == 0, float("-inf"))

        # converts each row into values between 0 and 1 that sum to 1.
        attention_weights = torch.softmax(scores, dim=-1)

        output = attention_weights @ value

        return output


# - Query: what you're searching for.
# - Key: the searchable description of each item.
# - Value: the actual information associated with that item.
