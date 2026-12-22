import math

import torch
from torch import nn


class InputEmbeddings(nn.Module):
    def __init__(self, d_model: int, vocab_size: int):
        super().__init__()  # calls __init__ of parent class (nn.Module)
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.embeddings = nn.Parameter(
            torch.empty(vocab_size, d_model)
        )  # create a learnable matrix (vocab_size X d_model)

        nn.init.normal_(
            self.embeddings, mean=0.0, std=0.02
        )  # fill dummy values in the matrix with mean 0.0 following a gussian curve

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        embeddings = self.embeddings[
            token_ids
        ]  # retrieve embedding vectors using token IDs
        return embeddings * math.sqrt(
            self.d_model
        )  # scaled by sqrt(d_model), following the original paper
