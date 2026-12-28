import torch
from torch import nn

from tiny_transformer.model.dropout import Dropout
from tiny_transformer.model.feed_forward import PositionWiseFeedForward
from tiny_transformer.model.layer_normalization import LayerNormalization
from tiny_transformer.model.multi_head_attention import MultiHeadAttention


class DecoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.self_attention = MultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads,
        )
        self.cross_attention = MultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads,
        )
        self.feed_forward = PositionWiseFeedForward(
            d_model=d_model,
            d_ff=d_ff,
        )

        # Three Layer Normalization modules.
        self.norm1 = LayerNormalization(d_model)
        self.norm2 = LayerNormalization(d_model)
        self.norm3 = LayerNormalization(d_model)

        # Three Dropout modules.
        self.dropout1 = Dropout(p=dropout)
        self.dropout2 = Dropout(p=dropout)
        self.dropout3 = Dropout(p=dropout)

    def forward(
        self,
        x: torch.Tensor,
        encoder_output: torch.Tensor,
        self_mask: torch.Tensor | None = None,
        cross_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:

        # 1. Masked Multi-Head Self-Attention.
        self_attention_output = self.self_attention(
            x,
            x,
            x,
            self_mask,
        )

        x = self.norm1(x + self.dropout1(self_attention_output))

        # 2. Encoder-Decoder Cross-Attention.
        cross_attention_output = self.cross_attention(
            x,
            encoder_output,
            encoder_output,
            cross_mask,
        )

        x = self.norm2(x + self.dropout2(cross_attention_output))
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout3(ff_output))

        return x
