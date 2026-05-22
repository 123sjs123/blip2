"""
Projection Layer + Frozen Language Decoder (OPT-125m) for Mini-BLIP2.
Maps Q-Former output to LM embedding space and generates captions.
"""

import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
import torch.nn as nn
from transformers import OPTForCausalLM


class FrozenLanguageDecoder(nn.Module):
    """Projection layer + frozen OPT-125m language decoder."""

    def __init__(
        self,
        model_name: str = "facebook/opt-125m",
        qformer_hidden_size: int = 512,
        num_queries: int = 16,
    ):
        super().__init__()

        # Load OPT model in float32 to match Q-Former output dtype
        self.opt = OPTForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
        self.embed_tokens = self.opt.model.decoder.embed_tokens
        lm_hidden = self.opt.config.hidden_size  # 768
        self.lm_hidden = lm_hidden

        # Freeze all OPT parameters
        for param in self.opt.parameters():
            param.requires_grad = False

        # Projection: Q-Former output → OPT embedding space
        self.projection = nn.Sequential(
            nn.Linear(qformer_hidden_size, lm_hidden),
            nn.LayerNorm(lm_hidden),
        )

        self.num_queries = num_queries

    @property
    def tokenizer_config(self):
        """Return info needed to load the matching tokenizer."""
        return {"pretrained_model_name_or_path": "facebook/opt-125m"}

    def forward(
        self,
        query_output: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ):
        """
        Args:
            query_output:   (B, num_queries, q_hidden) — from Q-Former
            input_ids:      (B, L) — tokenized caption
            attention_mask: (B, L) — 1 for real tokens, 0 for padding
        Returns:
            logits: (B, num_queries+L, vocab_size)
            labels: (B, num_queries+L) — -100 for soft-prompt positions
        """
        B = query_output.shape[0]

        # Project Q-Former output to LM embedding space
        soft_prompts = self.projection(query_output)  # (B, 16, 768)

        # Get text embeddings from OPT's embedding layer
        text_embeds = self.embed_tokens(input_ids)  # (B, L, 768)

        # Concatenate: soft prompts first, then text
        inputs_embeds = torch.cat([soft_prompts, text_embeds], dim=1)  # (B, 16+L, 768)

        # Build combined attention mask: soft prompts + text mask
        soft_mask = torch.ones(B, self.num_queries, device=input_ids.device)
        combined_mask = torch.cat([soft_mask, attention_mask], dim=1)  # (B, 16+L)

        # Labels: -100 for soft prompts, real token ids for text
        soft_labels = torch.full(
            (B, self.num_queries), -100, dtype=torch.long, device=input_ids.device
        )
        labels = torch.cat([soft_labels, input_ids], dim=1)  # (B, 16+L)

        # Forward through frozen OPT
        outputs = self.opt(
            inputs_embeds=inputs_embeds,
            attention_mask=combined_mask,
            labels=labels,
        )

        return {
            "loss": outputs.loss,
            "logits": outputs.logits,
        }

    @torch.no_grad()
    def generate(
        self,
        query_output: torch.Tensor,
        tokenizer,
        max_length: int = 30,
        num_beams: int = 1,
    ) -> list[str]:
        """
        Generate captions from Q-Former output.
        Uses OPT's built-in generate() with soft prompts as prefix embeddings.
        """
        B = query_output.shape[0]
        soft_prompts = self.projection(query_output)  # (B, 16, 768)
        device = soft_prompts.device

        # BOS token for OPT is </s> (id=2). This gives the LM a proper start.
        bos_id = tokenizer.bos_token_id or 0
        bos_embed = self.embed_tokens(torch.tensor([[bos_id]], device=device))
        prompt_embeds = torch.cat([soft_prompts, bos_embed], dim=1)  # (B, 17, 768)
        prompt_mask = torch.ones(B, 17, device=device, dtype=torch.long)

        # Create dummy input_ids to silence repetition_penalty / ngram warnings.
        # All zeros means "no token" — the actual content is in inputs_embeds.
        dummy_ids = torch.zeros(B, 17, device=device, dtype=torch.long)

        gen_kwargs = {
            "input_ids": dummy_ids,
            "inputs_embeds": prompt_embeds,
            "attention_mask": prompt_mask,
            "max_length": max_length + 17,
            "num_beams": num_beams,
            "do_sample": False,
            "early_stopping": True,
            "no_repeat_ngram_size": 3,
            "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        outputs = self.opt.generate(**gen_kwargs)

        # Decode, skipping the soft-prompt prefix (17 tokens)
        captions = tokenizer.batch_decode(outputs[:, 17:], skip_special_tokens=True)
        cleaned = []
        for c in captions:
            c = c.strip()
            # Truncate at "<s>" (generated BOS) — common degeneration point
            if "<s>" in c:
                c = c.split("<s>")[0].strip()
            # Truncate at bracket tokens like [R], [A], [P] etc.
            bracket_idx = c.find("[")
            if bracket_idx > 0:
                c = c[:bracket_idx].strip()
            # Truncate at BPE fragment: period followed immediately by lowercase
            for i in range(len(c) - 1):
                if c[i] == "." and c[i + 1].islower():
                    c = c[:i + 1].strip()
                    break
            cleaned.append(c)
        return cleaned


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from dataset import Flickr8kDataset
    from vision_encoder import FrozenVisionEncoder
    from qformer import MiniQFormer
    from transformers import AutoTokenizer

    print("Loading components...")
    vision = FrozenVisionEncoder()
    qformer = MiniQFormer()
    decoder = FrozenLanguageDecoder()

    # Count params
    proj_trainable = sum(p.numel() for p in decoder.projection.parameters() if p.requires_grad)
    lm_trainable = sum(p.numel() for p in decoder.opt.parameters() if p.requires_grad)
    print(f"Projection trainable: {proj_trainable:,}")
    print(f"LM trainable: {lm_trainable:,}")
    print(f"Total trainable: {proj_trainable + lm_trainable:,}")

    # Load tokenizer and dataset
    tokenizer = AutoTokenizer.from_pretrained("facebook/opt-125m")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    ds = Flickr8kDataset(split="train")
    pixel = ds[0]["pixel_values"].unsqueeze(0)
    caption = ds[0]["caption"]

    # Forward pass
    with torch.no_grad():
        img_feat = vision(pixel)
    query_out = qformer.forward_image(img_feat)

    # Tokenize caption
    tokens = tokenizer(
        caption, return_tensors="pt", padding="max_length",
        truncation=True, max_length=32,
    )

    result = decoder(query_out, tokens["input_ids"], tokens["attention_mask"])
    print(f"\nForward pass:")
    print(f"  Image → Vision:  {pixel.shape} → {img_feat.shape}")
    print(f"  Vision → QFormer: {img_feat.shape} → {query_out.shape}")
    print(f"  Caption tokens:   {tokens['input_ids'].shape}")
    print(f"  Loss:             {result['loss'].item():.4f}")
    print(f"  Logits shape:     {result['logits'].shape}")

    # Test generation
    print(f"\nGeneration test:")
    print(f"  Ground truth: {caption}")
    gen = decoder.generate(query_out, tokenizer, max_length=32)
    print(f"  Generated:    {gen[0]}")
