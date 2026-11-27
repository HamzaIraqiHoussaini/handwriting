from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from handwriting.models.common import group_norm, timestep_embedding


class LineVAE(nn.Module):
    def __init__(self, latent_channels: int = 4):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 4, stride=2, padding=1),
            group_norm(32),
            nn.SiLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            group_norm(64),
            nn.SiLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            group_norm(128),
            nn.SiLU(),
        )
        self.to_stats = nn.Conv2d(128, latent_channels * 2, 1)
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_channels, 128, 1),
            group_norm(128),
            nn.SiLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            group_norm(64),
            nn.SiLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            group_norm(32),
            nn.SiLU(),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),
            group_norm(16),
            nn.SiLU(),
            nn.Conv2d(16, 1, 3, padding=1),
        )

    def encode(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        stats = self.to_stats(self.encoder(images))
        mean, logvar = stats.chunk(2, dim=1)
        return mean, logvar.clamp(-8, 8)

    def reparameterize(self, mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mean + torch.randn_like(std) * std

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.decoder(latent))


class CharEncoder(nn.Module):
    def __init__(self, vocab: int, dim: int, max_len: int):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim, padding_idx=0)
        self.pos = nn.Embedding(max_len, dim)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        length = token_ids.shape[1]
        positions = torch.arange(length, device=token_ids.device).clamp(max=self.pos.num_embeddings - 1)
        return self.emb(token_ids) + self.pos(positions)[None]


class CrossAttention2d(nn.Module):
    def __init__(self, dim: int, ctx_dim: int, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.norm = group_norm(dim)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(ctx_dim, dim)
        self.v = nn.Linear(ctx_dim, dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, images: torch.Tensor, context: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = images.shape
        tokens = self.norm(images).flatten(2).transpose(1, 2)
        query = self._heads(self.q(tokens))
        key = self._heads(self.k(context))
        value = self._heads(self.v(context))
        scores = torch.matmul(query, key.transpose(-2, -1)) * self.scale
        scores = scores.masked_fill(~mask[:, None, None, :], torch.finfo(scores.dtype).min)
        weights = scores.softmax(dim=-1)
        mixed = torch.matmul(weights, value)
        mixed = mixed.transpose(1, 2).reshape(batch, height * width, channels)
        return self.proj(mixed).transpose(1, 2).reshape(batch, channels, height, width)

    def _heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch, length, channels = tensor.shape
        head_dim = channels // self.heads
        return tensor.view(batch, length, self.heads, head_dim).transpose(1, 2)


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, time_dim: int, ctx_dim: int, attn: bool):
        super().__init__()
        self.norm1 = group_norm(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.norm2 = group_norm(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.time = nn.Linear(time_dim, cout)
        self.skip = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, 1)
        self.attn = CrossAttention2d(cout, ctx_dim) if attn else None

    def forward(
        self,
        images: torch.Tensor,
        time: torch.Tensor,
        context: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.conv1(F.silu(self.norm1(images)))
        hidden = hidden + self.time(F.silu(time))[:, :, None, None]
        hidden = self.conv2(F.silu(self.norm2(hidden)))
        hidden = hidden + self.skip(images)
        if self.attn is not None:
            hidden = hidden + self.attn(hidden, context, mask)
        return hidden


class Denoiser(nn.Module):
    def __init__(self, latent_channels: int = 4, width: int = 64, ctx_dim: int = 128):
        super().__init__()
        time_dim = 256
        self.time_mlp = nn.Sequential(nn.Linear(128, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim))
        self.input = nn.Conv2d(latent_channels, width, 3, padding=1)
        self.down = ResBlock(width, width, time_dim, ctx_dim, attn=False)
        self.down_sample = nn.Conv2d(width, width, 4, stride=2, padding=1)
        self.mid_in = nn.Conv2d(width, width + 32, 1)
        self.mid = ResBlock(width + 32, width + 32, time_dim, ctx_dim, attn=True)
        self.up_sample = nn.Upsample(scale_factor=2, mode="nearest")
        self.up_reduce = nn.Conv2d((width + 32) + width, width, 1)
        self.up = ResBlock(width, width, time_dim, ctx_dim, attn=True)
        self.output = nn.Conv2d(width, latent_channels, 3, padding=1)

    def forward(
        self,
        latent: torch.Tensor,
        timesteps: torch.Tensor,
        context: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        time = self.time_mlp(timestep_embedding(timesteps, 128))
        skip = self.input(latent)
        hidden = self.down_sample(self.down(skip, time, context, mask))
        hidden = self.mid(self.mid_in(hidden), time, context, mask)
        hidden = self.up_sample(hidden)
        if hidden.shape[-2:] != skip.shape[-2:]:
            hidden = F.interpolate(hidden, size=skip.shape[-2:], mode="nearest")
        hidden = self.up(self.up_reduce(torch.cat([hidden, skip], dim=1)), time, context, mask)
        return self.output(hidden)


class DiffusionSchedule(nn.Module):
    def __init__(self, steps: int):
        super().__init__()
        # Cosine schedule. A short linear schedule never reaches pure noise, so
        # sampling from randn was outside the distribution the denoiser saw.
        positions = torch.linspace(0, 1, steps + 1)
        offset = 0.008
        scale = torch.cos((positions + offset) / (1 + offset) * torch.pi * 0.5) ** 2
        alpha = scale / scale[0]
        betas = (1.0 - alpha[1:] / alpha[:-1]).clamp(1e-6, 0.999)
        self.register_buffer("alpha_bar", torch.cumprod(1.0 - betas, dim=0))
        self.steps = steps

    def q_sample(self, latent: torch.Tensor, timesteps: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        bar = self.alpha_bar[timesteps].view(-1, 1, 1, 1)
        return bar.sqrt() * latent + (1.0 - bar).sqrt() * noise


class LineGenerator(nn.Module):
    def __init__(
        self,
        vocab: int,
        style_dim: int = 256,
        max_chars: int = 96,
        diffusion_steps: int = 200,
        ctx_dim: int = 128,
    ):
        super().__init__()
        self.vae = LineVAE()
        self.chars = CharEncoder(vocab, ctx_dim, max_chars)
        self.style_proj = nn.Linear(style_dim, ctx_dim)
        self.unet = Denoiser(ctx_dim=ctx_dim)
        self.schedule = DiffusionSchedule(diffusion_steps)
        self.max_chars = max_chars

    def condition(self, style: torch.Tensor, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        characters = self.chars(token_ids)
        style_token = self.style_proj(style).unsqueeze(1)
        context = torch.cat([style_token, characters], dim=1)
        valid = token_ids != 0
        style_valid = torch.ones(token_ids.shape[0], 1, dtype=torch.bool, device=token_ids.device)
        return context, torch.cat([style_valid, valid], dim=1)

    def sample(
        self,
        style: torch.Tensor,
        token_ids: torch.Tensor,
        steps: int,
        height: int = 64,
        width: int = 512,
    ) -> torch.Tensor:
        self.eval()
        context, mask = self.condition(style, token_ids)
        mean, _logvar = self.vae.encode(torch.zeros(1, 1, height, width, device=style.device))
        latent = torch.randn(style.shape[0], *mean.shape[1:], device=style.device)
        timesteps = torch.linspace(self.schedule.steps - 1, 0, steps, device=style.device).long()
        for index, current in enumerate(timesteps):
            following = timesteps[index + 1] if index + 1 < len(timesteps) else None
            batch_t = current.expand(style.shape[0])
            clean = self.unet(latent, batch_t, context, mask)
            latent = self._ddim(latent, clean, batch_t, None if following is None else following.expand(style.shape[0]))
        return self.vae.decode(latent)

    def _ddim(
        self,
        latent: torch.Tensor,
        clean: torch.Tensor,
        timesteps: torch.Tensor,
        previous: torch.Tensor | None,
    ) -> torch.Tensor:
        """Step using an x0 prediction. Epsilon prediction is unstable once alpha is near zero."""
        clean = clean.clamp(-4, 4)
        if previous is None:
            return clean
        bar = self.schedule.alpha_bar[timesteps].view(-1, 1, 1, 1)
        bar_prev = self.schedule.alpha_bar[previous].view(-1, 1, 1, 1)
        epsilon = (latent - bar.sqrt() * clean) / (1.0 - bar).sqrt().clamp(min=1e-4)
        return bar_prev.sqrt() * clean + (1.0 - bar_prev).sqrt() * epsilon


def kl_divergence(mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    return -0.5 * torch.mean(1 + logvar - mean.pow(2) - logvar.exp())


def generator_step(
    model: LineGenerator,
    images: torch.Tensor,
    token_ids: torch.Tensor,
    style: torch.Tensor,
    *,
    kl_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """VAE reconstruction plus noise prediction. Returns decoded clean latent for the critic."""
    mean, logvar = model.vae.encode(images)
    latent = model.vae.reparameterize(mean, logvar)
    reconstructed = model.vae.decode(latent)
    reconstruction = F.mse_loss(reconstructed, images)
    kl = kl_divergence(mean, logvar)
    timesteps = torch.randint(0, model.schedule.steps, (images.shape[0],), device=images.device)
    noise = torch.randn_like(latent)
    noisy = model.schedule.q_sample(latent.detach(), timesteps, noise)
    context, mask = model.condition(style, token_ids)
    predicted = model.unet(noisy, timesteps, context, mask)
    diffusion = F.mse_loss(predicted, latent.detach())
    total = reconstruction + kl_weight * kl + diffusion
    parts = {
        "reconstruction": float(reconstruction.detach()),
        "kl": float(kl.detach()),
        "diffusion": float(diffusion.detach()),
        "timestep": float(timesteps.detach().float().mean()),
    }
    clean = model._ddim(noisy, predicted, timesteps, None)
    decoded = model.vae.decode(clean)
    return total, decoded, parts
