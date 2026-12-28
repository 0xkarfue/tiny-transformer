import torch
from torch import nn

from tiny_transformer.model.decoder import Decoder
from tiny_transformer.model.embeddings import InputEmbeddings
from tiny_transformer.model.encoder import Encoder
from tiny_transformer.model.positional_encoding import PositionalEncoding


class Transformer(nn.Module):
    def __init__(
        self,
        source_vocab_size: int,
        target_vocab_size: int,
        d_model: int = 512,
        num_heads: int = 8,
        d_ff: int = 2048,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        max_seq_len: int = 512,
        dropout: float = 0.1,
        source_pad_id: int = 0,
        target_pad_id: int = 0,
    ):
        super().__init__()

        self.source_pad_id = source_pad_id
        self.target_pad_id = target_pad_id

        # Source and target embeddings.
        self.source_embedding = InputEmbeddings(
            d_model=d_model,
            vocab_size=source_vocab_size,
        )

        self.target_embedding = InputEmbeddings(
            d_model=d_model,
            vocab_size=target_vocab_size,
        )

        # Positional encodings.
        self.source_position = PositionalEncoding(
            d_model=d_model,
            max_seq_len=max_seq_len,
            dropout=dropout,
        )

        self.target_position = PositionalEncoding(
            d_model=d_model,
            max_seq_len=max_seq_len,
            dropout=dropout,
        )

        # Encoder and Decoder stacks.
        self.encoder = Encoder(
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            num_layers=num_encoder_layers,
            dropout=dropout,
        )

        self.decoder = Decoder(
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            num_layers=num_decoder_layers,
            dropout=dropout,
        )

        # Final projection from model dimension to target vocabulary.
        self.output_weight = nn.Parameter(torch.empty(d_model, target_vocab_size))
        self.output_bias = nn.Parameter(torch.zeros(target_vocab_size))

        nn.init.xavier_uniform_(self.output_weight)

    def create_source_mask(
        self,
        source_ids: torch.Tensor,
    ) -> torch.Tensor:

        source_mask = source_ids != self.source_pad_id

        return source_mask[:, None, None, :]

    def create_target_mask(
        self,
        target_ids: torch.Tensor,
    ) -> torch.Tensor:

        target_len = target_ids.shape

        # Prevent each position from seeing future positions.
        future_mask = torch.triu(
            torch.ones(
                target_len,
                target_len,
                dtype=torch.bool,
                device=target_ids.device,
            ),
            diagonal=1,
        )

        causal_mask = ~future_mask

        # Prevent attention to target padding tokens.
        padding_mask = target_ids != self.target_pad_id
        padding_mask = padding_mask[:, None, None, :]

        # Combine causal and padding masks.
        target_mask = causal_mask[None, None, :, :] & padding_mask

        return target_mask

    def forward(
        self,
        source_ids: torch.Tensor,
        target_ids: torch.Tensor,
    ) -> torch.Tensor:

        # Create attention masks.
        source_mask = self.create_source_mask(source_ids)
        target_mask = self.create_target_mask(target_ids)

        # Source embedding and positional encoding.
        source_embeddings = self.source_embedding(source_ids)
        source_embeddings = self.source_position(source_embeddings)

        # Encoder.
        encoder_output = self.encoder(
            source_embeddings,
            source_mask,
        )

        # Target embedding and positional encoding.
        target_embeddings = self.target_embedding(target_ids)
        target_embeddings = self.target_position(target_embeddings)

        # Decoder.
        decoder_output = self.decoder(
            target_embeddings,
            encoder_output,
            target_mask,
            source_mask,
        )

        # Convert decoder representations into vocabulary logits.
        logits = decoder_output @ self.output_weight + self.output_bias

        return logits
