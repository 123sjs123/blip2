"""
Loss functions for Mini-BLIP2 training:
  - ITC (Image-Text Contrastive): aligns image & text representations
  - ITM (Image-Text Matching): binary match/no-match classification
  - ITG (Image-Guided Text Generation): cross-entropy via frozen LM
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_itc_loss(
    img_feat: torch.Tensor,
    txt_feat: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """
    InfoNCE contrastive loss between image and text global representations.

    Args:
        img_feat: (B, D) — image representations (first query token, L2-normalized)
        txt_feat: (B, D) — text representations  (first query token, L2-normalized)
        temperature: softmax temperature
    Returns:
        scalar loss
    """
    B = img_feat.shape[0]

    # L2 normalize
    img_feat = F.normalize(img_feat, dim=-1)
    txt_feat = F.normalize(txt_feat, dim=-1)

    # Cosine similarity matrix: (B, B)
    logits = img_feat @ txt_feat.T / temperature

    # Labels: diagonal elements are the positive pairs
    labels = torch.arange(B, device=img_feat.device)

    # Symmetric loss: image→text + text→image
    loss_i2t = F.cross_entropy(logits, labels)
    loss_t2i = F.cross_entropy(logits.T, labels)

    return (loss_i2t + loss_t2i) / 2.0


def compute_itm_loss(
    itm_logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """
    Binary cross-entropy for image-text matching.

    Args:
        itm_logits: (B, 2) — [no_match, match] logits
        labels: (B,) — 1 for match, 0 for no-match
    Returns:
        scalar loss
    """
    return F.cross_entropy(itm_logits, labels)


def compute_itg_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """
    Language modeling cross-entropy for caption generation.
    Alias for cross-entropy with ignore_index.

    Args:
        logits: (B, L, vocab_size)
        labels: (B, L) — -100 for positions to ignore (soft prompts)
    Returns:
        scalar loss
    """
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        labels.reshape(-1),
        ignore_index=ignore_index,
    )


class MiniBLIP2Loss(nn.Module):
    """Combined loss with ITC + ITM + ITG, equal weights."""

    def __init__(self, itc_temperature: float = 0.07):
        super().__init__()
        self.itc_temperature = itc_temperature
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=-100)

    def forward(
        self,
        img_query: torch.Tensor,   # (B, N, D) — image query output
        txt_query: torch.Tensor,   # (B, N, D) — text query output
        itm_logits: torch.Tensor,  # (B, 2)
        itg_logits: torch.Tensor,  # (B, L, vocab_size)
        itg_labels: torch.Tensor,  # (B, L)
        itm_labels: torch.Tensor,  # (B,) — 1=match, 0=no-match
    ) -> dict[str, torch.Tensor]:
        B = img_query.shape[0]

        # ITC: use first query token as global representation
        itc_loss = compute_itc_loss(
            img_query[:, 0, :],
            txt_query[:, 0, :],
            temperature=self.itc_temperature,
        )

        # ITM: binary classification
        itm_loss = compute_itm_loss(itm_logits, itm_labels)

        # ITG: language modeling
        itg_loss = compute_itg_loss(itg_logits, itg_labels)

        # Equal-weight combination
        total_loss = itc_loss + itm_loss + itg_loss

        return {
            "total": total_loss,
            "itc": itc_loss,
            "itm": itm_loss,
            "itg": itg_loss,
        }


if __name__ == "__main__":
    # Quick smoke test
    B, N, D, V = 4, 16, 512, 50272
    L = 20

    loss_fn = MiniBLIP2Loss()

    img_q = torch.randn(B, N, D)
    txt_q = torch.randn(B, N, D)
    itm_logits = torch.randn(B, 2)
    itg_logits = torch.randn(B, N + L, V)
    itg_labels = torch.randint(0, V, (B, N + L))
    itg_labels[:, :N] = -100  # mask soft prompt positions
    itm_labels = torch.ones(B, dtype=torch.long)

    losses = loss_fn(img_q, txt_q, itm_logits, itg_logits, itg_labels, itm_labels)

    print("Loss smoke test:")
    for k, v in losses.items():
        print(f"  {k}: {v.item():.4f}")
