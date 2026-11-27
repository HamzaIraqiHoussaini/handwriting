from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from handwriting.models.common import group_norm


class StyleEncoder(nn.Module):
    """Convolutional encoder. Global pooling accepts variable line widths."""

    def __init__(self, dim: int = 256):
        super().__init__()
        channels = [1, 32, 64, 128, 256]
        layers: list[nn.Module] = []
        for incoming, outgoing in zip(channels, channels[1:]):
            layers.extend(
                [
                    nn.Conv2d(incoming, outgoing, kernel_size=4, stride=2, padding=1),
                    group_norm(outgoing),
                    nn.SiLU(),
                ]
            )
        self.net = nn.Sequential(*layers)
        self.proj = nn.Linear(256, dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        hidden = self.net(images)
        # Paper is most of the crop. A flat mean is the background, so pool on the ink.
        ink = 1.0 - images.clamp(0, 1)
        weight = F.adaptive_avg_pool2d(ink, hidden.shape[-2:])
        denom = weight.sum(dim=(2, 3), keepdim=True).clamp_min(1e-4)
        pooled = (hidden * weight).sum(dim=(2, 3)) / denom.flatten(1)
        return self.proj(pooled)


class StylePredictor(nn.Module):
    def __init__(self, dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        return self.net(context)


class WriterHead(nn.Module):
    def __init__(self, dim: int, writers: int):
        super().__init__()
        self.fc = nn.Linear(dim, writers)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.fc(embeddings)


def variance_loss(embeddings: torch.Tensor) -> torch.Tensor:
    if embeddings.shape[0] < 2:
        return embeddings.new_zeros(())
    std = torch.sqrt(embeddings.var(dim=0) + 1e-4)
    # Two-sided so a dimension cannot run off to escape the covariance term.
    # The log barrier still pushes when a dimension is nearly constant.
    target = (std - 1.0).pow(2).mean()
    barrier = F.relu(-torch.log(std.clamp_min(1e-3))).mean()
    return target + barrier


def covariance_loss(embeddings: torch.Tensor) -> torch.Tensor:
    if embeddings.shape[0] < 2:
        return embeddings.new_zeros(())
    centered = embeddings - embeddings.mean(dim=0)
    cov = centered.transpose(0, 1) @ centered / (embeddings.shape[0] - 1)
    diagonal = cov.diagonal()
    return (cov.pow(2).sum() - diagonal.pow(2).sum()) / embeddings.shape[1]


def jepa_losses(
    encoder: StyleEncoder,
    predictor: StylePredictor,
    crops: torch.Tensor,
    writer_head: WriterHead | None = None,
    writer_index: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Predict one crop's latent from the mean of the writer's other crops."""
    batch, views, channels, height, width = crops.shape
    flat = crops.reshape(batch * views, channels, height, width)
    latent = encoder(flat).view(batch, views, -1)
    target = latent[:, 0]
    context = latent[:, 1:].mean(dim=1)
    predicted = predictor(context)
    prediction = F.mse_loss(predicted, target.detach())
    flat = latent.reshape(batch * views, -1)
    variance = variance_loss(flat)
    losses = {"prediction": prediction, "variance": variance, "covariance": covariance_loss(flat)}
    if writer_head is not None and writer_index is not None:
        losses["writer"] = F.cross_entropy(writer_head(context), writer_index)
    return losses
