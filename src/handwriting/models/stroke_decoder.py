from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class StrokeDecoder(nn.Module):
    """Autoregressive pen model conditioned on the same style token as the line generator."""

    def __init__(self, vocab: int, style_dim: int = 256, hidden: int = 128, max_len: int = 256):
        super().__init__()
        self.max_len = max_len
        self.hidden = hidden
        self.chars = nn.Embedding(vocab, hidden, padding_idx=0)
        self.char_pos = nn.Embedding(128, hidden)
        self.style_proj = nn.Linear(style_dim, hidden)
        self.input = nn.Linear(3, hidden)
        self.pos = nn.Embedding(max_len, hidden)
        layer = nn.TransformerDecoderLayer(
            d_model=hidden,
            nhead=4,
            dim_feedforward=hidden * 2,
            dropout=0.1,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=3)
        self.output = nn.Linear(hidden, 3)

    def memory(self, style: torch.Tensor, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        length = token_ids.shape[1]
        positions = torch.arange(length, device=token_ids.device).clamp(max=self.char_pos.num_embeddings - 1)
        characters = self.chars(token_ids) + self.char_pos(positions)[None]
        style_token = self.style_proj(style).unsqueeze(1)
        memory = torch.cat([style_token, characters], dim=1)
        valid = token_ids != 0
        style_valid = torch.ones(token_ids.shape[0], 1, dtype=torch.bool, device=token_ids.device)
        padding = ~torch.cat([style_valid, valid], dim=1)
        return memory, padding

    def forward(
        self,
        steps: torch.Tensor,
        style: torch.Tensor,
        token_ids: torch.Tensor,
        step_padding: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """steps are previous (dx, dy, pen), shape B,T,3. Predict the next point."""
        batch, length, _channels = steps.shape
        positions = torch.arange(length, device=steps.device).clamp(max=self.max_len - 1)
        hidden = self.input(steps) + self.pos(positions)[None] + self.style_proj(style)[:, None, :]
        memory, memory_padding = self.memory(style, token_ids)
        causal = torch.triu(torch.ones(length, length, dtype=torch.bool, device=steps.device), diagonal=1)
        decoded = self.decoder(
            hidden,
            memory,
            tgt_mask=causal,
            tgt_key_padding_mask=step_padding,
            memory_key_padding_mask=memory_padding,
        )
        return self.output(decoded)


@torch.no_grad()
def generate_strokes(model: StrokeDecoder, style: torch.Tensor, token_ids: torch.Tensor, length: int) -> torch.Tensor:
    """Roll out (dx, dy, pen) from a zero start. Pen is a hard 0/1. Deltas stay normalized."""
    steps = torch.zeros(style.shape[0], 1, 3, device=style.device, dtype=style.dtype)
    pieces = []
    for _ in range(length):
        predicted = model(steps, style, token_ids)[:, -1]
        point = torch.stack(
            [predicted[:, 0], predicted[:, 1], (predicted[:, 2].sigmoid() > 0.5).to(predicted.dtype)],
            dim=-1,
        )
        pieces.append(point)
        steps = torch.cat([steps, point.unsqueeze(1)], dim=1)
    return torch.stack(pieces, dim=1)


def stroke_loss(predicted: torch.Tensor, target: torch.Tensor, padding: torch.Tensor | None) -> torch.Tensor:
    coord = F.mse_loss(predicted[..., :2], target[..., :2], reduction="none").mean(dim=-1)
    pen = F.binary_cross_entropy_with_logits(predicted[..., 2], target[..., 2], reduction="none")
    # Page-level files contain long pen-up jumps. Keep them, but let the ink carry the coordinate loss.
    point = coord * (0.1 + 0.9 * target[..., 2]) + pen
    if padding is None:
        return point.mean()
    keep = ~padding
    return point[keep].mean() if keep.any() else point.mean()


def teacher_force(sequence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """sequence is B,T,3 of the points to predict. Input is a zero step followed by sequence[:-1]."""
    zeros = torch.zeros(sequence.shape[0], 1, 3, device=sequence.device, dtype=sequence.dtype)
    return torch.cat([zeros, sequence[:, :-1]], dim=1), sequence
