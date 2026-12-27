import math

import torch
from torch import nn

# - Query: what you're searching for.
# - Key: the searchable description of each item.
# - Value: the actual information associated with that item.


class ScaledDotProductAttention(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:

        scores = query @ key.transpose(-2, -1)

        # Scale scores using the dimension of each attention head.
        d_k = query.size(-1)
        scores = scores / math.sqrt(d_k)

        # Apply the optional attention mask.
        if mask is not None:
            # identify the position to block and change it to negative infinity as softmax gives 0 weight to postition of score -infinity.
            scores = scores.masked_fill(
                mask == 0,
                float("-inf"),
            )

        # Convert scores into normalized attention weights.
        attention_weights = torch.softmax(scores, dim=-1)

        # Combine Value vectors using the attention weights.
        output = attention_weights @ value

        return output
