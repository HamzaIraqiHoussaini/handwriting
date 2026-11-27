from __future__ import annotations

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel


class FrozenTrOCR(torch.nn.Module):
    """Frozen handwritten-line reader. Weights never train. The image grad does."""

    def __init__(self, name: str, device: torch.device):
        super().__init__()
        self.processor = TrOCRProcessor.from_pretrained(name)
        self.model = VisionEncoderDecoderModel.from_pretrained(name)
        self.model.to(device)
        self.model.eval()
        self.model.config.use_cache = False
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        try:
            self.model.gradient_checkpointing_enable()
        except Exception:
            pass
        tokenizer = self.processor.tokenizer
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        generation = self.model.generation_config
        pad_id = getattr(generation, "pad_token_id", None)
        if pad_id is None:
            pad_id = tokenizer.pad_token_id
        start_id = getattr(generation, "decoder_start_token_id", None)
        if start_id is None:
            start_id = getattr(self.model.config.decoder, "decoder_start_token_id", None)
        self.model.config.pad_token_id = pad_id
        self.model.config.decoder_start_token_id = start_id
        self.device = device

    def loss(self, images: torch.Tensor, texts: list[str]) -> torch.Tensor:
        pixels = self._pixels(images)
        encoded = self.processor.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )
        labels = encoded.input_ids.to(self.device)
        labels = labels.clone()
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        outputs = self.model(pixel_values=pixels, labels=labels)
        return outputs.loss

    @torch.no_grad()
    def read(self, images: list[Image.Image]) -> list[str]:
        pixels = self.processor(images, return_tensors="pt").pixel_values.to(self.device)
        generated = self.model.generate(pixels, max_new_tokens=64)
        return self.processor.batch_decode(generated, skip_special_tokens=True)

    def _pixels(self, images: torch.Tensor) -> torch.Tensor:
        if images.shape[1] == 1:
            images = images.repeat(1, 3, 1, 1)
        resized = F.interpolate(images, size=(384, 384), mode="bilinear", align_corners=False)
        return (resized - 0.5) / 0.5
