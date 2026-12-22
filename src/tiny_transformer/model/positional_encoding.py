import math

import torch
from torch import nn


class PositionalEncoding(nn.Module):
    def __init__(
        self,
        d_model: int,
        max_seq_len: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.d_model = d_model
        position = torch.arange(max_seq_len, dtype=torch.float32)

        position = position.unsqueeze(1)

        div_term = torch.arange(0, d_model, 2, dtype=torch.float32)

        div_term = torch.exp(div_term * (-math.log(10000.0) / d_model))

        pe = torch.zeros(max_seq_len, d_model)

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])

        self.register_buffer("pe", pe.unsqueeze(0))

        self.dropout = nn.Dropout(p=dropout)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        seq_len = embeddings.size(1)

        if seq_len > self.pe.size(1):
            raise ValueError(
                f"Sequence length {seq_len} exceeds "
                f"maximum supported length {self.pe.size(1)}."
            )

        embeddings = embeddings + self.pe[:, :seq_len, :]
        return self.dropout(embeddings)
