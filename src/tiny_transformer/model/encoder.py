import torch
from torch import nn

from tiny_transformer.model.encoder_layer import EncoderLayer


class Encoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        num_layers: int = 6,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.num_layers = num_layers

        # Create num_layers independent EncoderLayer instances.
        self.layers = nn.ModuleList(
            [
                EncoderLayer(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:

        # Pass x through every encoder layer.
        for layer in self.layers:
            x = layer(x, mask)

        return x
