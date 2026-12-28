import torch
from torch import nn

from tiny_transformer.model.attention import ScaledDotProductAttention


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()

        self.d_model = d_model
        self.num_heads = num_heads

        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")

        self.d_k = d_model // num_heads

        # Learnable projection matrices.
        self.query = nn.Parameter(torch.empty(d_model, d_model))
        self.key = nn.Parameter(torch.empty(d_model, d_model))
        self.value = nn.Parameter(torch.empty(d_model, d_model))
        self.output = nn.Parameter(torch.empty(d_model, d_model))

        # Initialize projection matrices.
        nn.init.xavier_normal_(self.query)
        nn.init.xavier_normal_(self.key)
        nn.init.xavier_normal_(self.value)
        nn.init.xavier_normal_(self.output)

        self.attention = ScaledDotProductAttention()

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape

        x = x.reshape(
            batch_size,
            seq_len,
            self.num_heads,
            self.d_k,
        )

        x = x.transpose(1, 2)

        return x

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:

        query = query @ self.query
        key = key @ self.key
        value = value @ self.value

        # split each projection into multiple heads.
        query = self.split_heads(query)
        key = self.split_heads(key)
        value = self.split_heads(value)

        attention_output: torch.Tensor = self.attention(
            query,
            key,
            value,
            mask,
        )

        # Combine all attention heads.
        attention_output = attention_output.transpose(1, 2)

        batch_size, seq_len, _, _ = attention_output.shape

        attention_output = attention_output.reshape(
            batch_size,
            seq_len,
            self.d_model,
        )

        # Final output projection.
        output = attention_output @ self.output

        return output
