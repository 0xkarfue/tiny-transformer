import torch
from torch import nn

from tiny_transformer.model.dropout import Dropout
from tiny_transformer.model.feed_forward import PositionWiseFeedForward
from tiny_transformer.model.layer_normalization import LayerNormalization
from tiny_transformer.model.multi_head_attention import MultiHeadAttention


class EncoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.attention = MultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads,
        )

        self.feed_forward = PositionWiseFeedForward(
            d_model=d_model,
            d_ff=d_ff,
        )

        # Layer Normalization.
        self.norm1 = LayerNormalization(d_model)
        self.norm2 = LayerNormalization(d_model)

        # Custom Dropout.
        self.dropout1 = Dropout(p=dropout)
        self.dropout2 = Dropout(p=dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:

        # Self-attention: Q, K and V all come from x.
        attention_output = self.attention(
            x,
            x,
            x,
            mask,
        )

        x = self.norm1(x + self.dropout1(attention_output))

        ff_output = self.feed_forward(x)

        x = self.norm2(x + self.dropout2(ff_output))

        return x
