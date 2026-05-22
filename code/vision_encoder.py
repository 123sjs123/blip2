"""
Mini-BLIP2 vision encoder wrapper.
Loads openai/clip-vit-base-patch32 and freezes all parameters.
"""

import os

# Use HF mirror for users in China
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
import torch.nn as nn
from transformers import CLIPVisionModel, CLIPImageProcessor


class FrozenVisionEncoder(nn.Module):
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        super().__init__()
        self.model = CLIPVisionModel.from_pretrained(model_name)
        self.processor = CLIPImageProcessor.from_pretrained(model_name)

        # Freeze all parameters
        for param in self.model.parameters():
            param.requires_grad = False

        self.hidden_size = self.model.config.hidden_size  # 768
        self.num_patches = self.model.config.image_size // self.model.config.patch_size  # 7
        self.num_tokens = self.num_patches ** 2 + 1  # 50 (49 patches + CLS)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pixel_values: (B, 3, 224, 224) — already preprocessed images
        Returns:
            image_embeds: (B, 50, 768) — patch embeddings (CLS + 49 patches)
        """
        with torch.no_grad():
            outputs = self.model(pixel_values=pixel_values, output_hidden_states=True)
            # outputs.last_hidden_state: (B, 50, 768)
            return outputs.last_hidden_state


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from dataset import Flickr8kDataset

    print("Loading vision encoder...")
    encoder = FrozenVisionEncoder()
    print(f"Hidden size: {encoder.hidden_size}")
    print(f"Patch tokens: {encoder.num_tokens}")

    # Quick test: encode one image
    ds = Flickr8kDataset(split="train")
    sample = ds[0]
    pixel = sample["pixel_values"].unsqueeze(0)  # (1, 3, 224, 224)

    with torch.no_grad():
        embeds = encoder(pixel)
    print(f"Input shape:  {pixel.shape}")
    print(f"Output shape: {embeds.shape}")
    frozen = sum(1 for p in encoder.parameters() if not p.requires_grad)
    trainable = sum(1 for p in encoder.parameters() if p.requires_grad)
    print(f"Frozen params: {frozen}, Trainable params: {trainable}")
