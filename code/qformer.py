"""
Mini Q-Former for BLIP-2.
Learnable query tokens interact with image/text features via self-attention
and cross-attention (inserted every 2 layers).

Config:
  - query tokens: 16
  - hidden size: 512
  - transformer layers: 6
  - cross-attention: inserted every 2 layers
  - image path:  cross-attends to vision encoder features
  - text path:   cross-attends to text features (shared self-attn weights)

Supports three losses:
  - ITC (Image-Text Contrastive): align image & text query representations
  - ITM (Image-Text Matching):    binary match/no-match classification
  - ITG (Image-Guided Text Generation): via projection + frozen LM
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttentionBlock(nn.Module):
    """Self-attention + FFN with residual connections and pre-norm."""

    def __init__(self, hidden_size: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            hidden_size, num_heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 4, hidden_size),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None):
        normed = self.norm1(x)
        attn_out, _ = self.self_attn(normed, normed, normed, attn_mask=attn_mask)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class CrossAttentionBlock(nn.Module):
    """Self-attention + Cross-attention + FFN with residual connections and pre-norm."""

    def __init__(self, hidden_size: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            hidden_size, num_heads, dropout=dropout, batch_first=True
        )
        self.cross_attn = nn.MultiheadAttention(
            hidden_size, num_heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.norm3 = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 4, hidden_size),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, feats: torch.Tensor, attn_mask: torch.Tensor | None = None):
        # Self-attention
        normed = self.norm1(x)
        attn_out, _ = self.self_attn(normed, normed, normed, attn_mask=attn_mask)
        x = x + attn_out
        # Cross-attention: queries attend to external features (image or text)
        normed = self.norm2(x)
        cross_out, _ = self.cross_attn(normed, feats, feats)
        x = x + cross_out
        # FFN
        x = x + self.ffn(self.norm3(x))
        return x


class MiniQFormer(nn.Module):
    """Mini Q-Former with dual image/text paths, shared self-attention weights."""

    def __init__(
        self,
        num_queries: int = 16,
        hidden_size: int = 512,
        num_heads: int = 8,
        num_layers: int = 6,
        cross_attn_interval: int = 2,
        vision_hidden_size: int = 768,
        lm_hidden_size: int = 768,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_queries = num_queries
        self.hidden_size = hidden_size

        # Learnable query tokens (shared across image and text paths)
        self.query_tokens = nn.Parameter(torch.empty(num_queries, hidden_size))
        nn.init.normal_(self.query_tokens, std=0.02)

        # Project image features (vision encoder → Q-Former dim)
        self.image_proj = nn.Sequential(
            nn.Linear(vision_hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
        )

        # Project text features (LM embedding → Q-Former dim)
        self.text_proj = nn.Sequential(
            nn.Linear(lm_hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
        )

        # Build layers with shared weights across both paths
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            layer_num = i + 1
            if layer_num % cross_attn_interval == 0:
                self.layers.append(CrossAttentionBlock(hidden_size, num_heads, dropout))
            else:
                self.layers.append(SelfAttentionBlock(hidden_size, num_heads, dropout))

        # ITM head: binary classifier (match / no-match)
        self.itm_head = nn.Sequential(
            nn.Linear(hidden_size * num_queries * 2, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 2),
        )

        self.num_layers = num_layers
        self.cross_attn_interval = cross_attn_interval

    def _run_layers(
        self,
        x: torch.Tensor,
        feats: torch.Tensor | None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run queries through all layers. If feats is None, cross-attn layers
        degrade to using x as key/value (self-attn only behavior)."""
        for layer in self.layers:
            if isinstance(layer, CrossAttentionBlock):
                kv = feats if feats is not None else x
                x = layer(x, kv, attn_mask=attn_mask)
            else:
                x = layer(x, attn_mask=attn_mask)
        return x

    def forward_image(self, image_features: torch.Tensor) -> torch.Tensor:
        """
        Image path: queries cross-attend to vision encoder features.
        Args:
            image_features: (B, 50, 768)
        Returns:
            query_output: (B, num_queries, hidden_size)
        """
        B = image_features.shape[0]
        x = self.query_tokens.unsqueeze(0).expand(B, -1, -1)
        feats = self.image_proj(image_features)  # (B, 50, 512)
        return self._run_layers(x, feats)

    def forward_text(self, text_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Text path: queries cross-attend to text features.
        Args:
            text_embeddings: (B, L, 768) — from LM embed_tokens (frozen)
        Returns:
            query_output: (B, num_queries, hidden_size)
        """
        B = text_embeddings.shape[0]
        x = self.query_tokens.unsqueeze(0).expand(B, -1, -1)
        feats = self.text_proj(text_embeddings)  # (B, L, 512)
        return self._run_layers(x, feats)

    def compute_itm(self, img_out: torch.Tensor, txt_out: torch.Tensor) -> torch.Tensor:
        """
        ITM binary classification.
        Args:
            img_out: (B, num_queries, hidden_size)
            txt_out: (B, num_queries, hidden_size)
        Returns:
            logits: (B, 2) — [no_match, match]
        """
        img_flat = img_out.reshape(img_out.shape[0], -1)  # (B, N*H)
        txt_flat = txt_out.reshape(txt_out.shape[0], -1)  # (B, N*H)
        fused = torch.cat([img_flat, txt_flat], dim=-1)    # (B, 2*N*H)
        return self.itm_head(fused)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from dataset import Flickr8kDataset
    from vision_encoder import FrozenVisionEncoder
    from transformers import AutoTokenizer

    print("Loading vision encoder and tokenizer...")
    vision = FrozenVisionEncoder()
    tokenizer = AutoTokenizer.from_pretrained("facebook/opt-125m")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Building Mini Q-Former...")
    qformer = MiniQFormer()
    trainable = sum(p.numel() for p in qformer.parameters() if p.requires_grad)
    total = sum(p.numel() for p in qformer.parameters())
    print(f"Q-Former params: {trainable:,} trainable / {total:,} total")

    # Load a sample
    ds = Flickr8kDataset(split="train")
    pixel = ds[0]["pixel_values"].unsqueeze(0)
    caption = ds[0]["caption"]

    # Image path
    with torch.no_grad():
        img_feat = vision(pixel)
    img_out = qformer.forward_image(img_feat)
    print(f"Image path:  {img_feat.shape} → {img_out.shape}")

    # Text path (using dummy OPT embeddings)
    tokens = tokenizer(caption, return_tensors="pt")
    # Simulate frozen LM embeddings with random projection
    dummy_text_emb = torch.randn(1, tokens["input_ids"].shape[1], 768)
    txt_out = qformer.forward_text(dummy_text_emb)
    print(f"Text path:   {dummy_text_emb.shape} → {txt_out.shape}")

    # ITM
    itm_logits = qformer.compute_itm(img_out, txt_out)
    print(f"ITM logits:  {itm_logits.shape}")

    # Layer structure
    print("\nLayer structure (shared weights):")
    for i, layer in enumerate(qformer.layers):
        tag = "[Self + Cross]" if isinstance(layer, CrossAttentionBlock) else "[Self only]   "
        print(f"  Layer {i + 1}: {tag}")
