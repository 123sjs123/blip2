"""
Mini-BLIP2 two-phase training loop.

Phase 1 (epochs 1-25): ITC + ITM + ITG joint loss, lr=1e-4
Phase 2 (epochs 26-50): ITG language modeling only, lr=1e-5

Optimizer: AdamW (β₁=0.9, β₂=0.98, weight_decay=0.05)
Early stopping on validation ITG loss (patience=10)
"""

import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from tqdm import tqdm
import argparse

sys.path.insert(0, os.path.dirname(__file__))

from dataset import Flickr8kDataset, collate_fn
from vision_encoder import FrozenVisionEncoder
from qformer import MiniQFormer
from language_decoder import FrozenLanguageDecoder
from losses import MiniBLIP2Loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--phase1_epochs", type=int, default=25)
    parser.add_argument("--phase2_epochs", type=int, default=25)
    parser.add_argument("--lr1", type=float, default=1e-4)
    parser.add_argument("--lr2", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--max_caption_len", type=int, default=32)
    parser.add_argument("--save_dir", type=str, default="./checkpoints")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    # Device
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    # Datasets
    train_ds = Flickr8kDataset(data_dir=args.data_dir, split="train")
    val_ds = Flickr8kDataset(data_dir=args.data_dir, split="val")
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=0,
    )
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained("facebook/opt-125m")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Models
    print("Loading models...")
    vision = FrozenVisionEncoder().to(device)
    qformer = MiniQFormer().to(device)
    decoder = FrozenLanguageDecoder().to(device)

    vision.eval()  # frozen
    qformer.train()
    decoder.opt.eval()  # frozen LM

    # Collect trainable params: Q-Former + Projection
    trainable_params = list(qformer.parameters()) + list(decoder.projection.parameters())
    total_trainable = sum(p.numel() for p in trainable_params)
    print(f"Trainable params: {total_trainable:,}")

    # Loss function
    loss_fn = MiniBLIP2Loss()

    # ===== Phase 1: ITC + ITM + ITG =====
    print(f"\n{'='*50}")
    print("Phase 1: ITC + ITM + ITG, lr=1e-4")
    print(f"{'='*50}")

    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.lr1,
        betas=(0.9, 0.98), weight_decay=0.05,
    )
    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(args.phase1_epochs):
        # ---- Train ----
        qformer.train()
        decoder.projection.train()
        train_losses = {"total": 0.0, "itc": 0.0, "itm": 0.0, "itg": 0.0}

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.phase1_epochs}")
        for batch in pbar:
            pixel = batch["pixel_values"].to(device)
            captions = batch["captions"]

            # Tokenize captions
            tokens = tokenizer(
                captions, return_tensors="pt", padding="max_length",
                truncation=True, max_length=args.max_caption_len,
            )
            input_ids = tokens["input_ids"].to(device)
            attn_mask = tokens["attention_mask"].to(device)

            # Text embeddings from frozen OPT
            with torch.no_grad():
                text_embeds = decoder.embed_tokens(input_ids)  # (B, L, 768)

            B = pixel.shape[0]

            # Vision encoder (frozen)
            with torch.no_grad():
                img_feat = vision(pixel)  # (B, 50, 768)

            # Q-Former: image path
            img_query = qformer.forward_image(img_feat)  # (B, 16, 512)

            # Q-Former: text path
            txt_query = qformer.forward_text(text_embeds)  # (B, 16, 512)

            # ITM: construct positive + negative pairs
            # Positive: image i with text i
            itm_pos = qformer.compute_itm(img_query, txt_query)  # (B, 2)
            # Negative: image i with text j (j != i, in-batch shuffle)
            neg_idx = torch.randperm(B, device=device)
            txt_query_neg = txt_query[neg_idx]
            itm_neg = qformer.compute_itm(img_query, txt_query_neg)  # (B, 2)
            itm_logits = torch.cat([itm_pos, itm_neg], dim=0)        # (2B, 2)
            itm_labels = torch.cat([
                torch.ones(B, device=device, dtype=torch.long),
                torch.zeros(B, device=device, dtype=torch.long),
            ])

            # ITG
            itg_result = decoder(img_query, input_ids, attn_mask)
            itg_logits = itg_result["logits"]
            itg_labels = torch.cat([
                torch.full((B, qformer.num_queries), -100, dtype=torch.long, device=device),
                input_ids,
            ], dim=1)

            # Combined loss
            losses = loss_fn(
                img_query, txt_query, itm_logits,
                itg_logits, itg_labels, itm_labels,
            )

            optimizer.zero_grad()
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()

            for k in train_losses:
                train_losses[k] += losses[k].item()

            pbar.set_postfix({
                "loss": f"{losses['total'].item():.3f}",
                "itc": f"{losses['itc'].item():.3f}",
                "itm": f"{losses['itm'].item():.3f}",
                "itg": f"{losses['itg'].item():.3f}",
            })

        n_batches = len(train_loader)
        train_losses = {k: v / n_batches for k, v in train_losses.items()}

        # ---- Validate ----
        val_loss = validate(val_loader, vision, qformer, decoder, tokenizer,
                           args.max_caption_len, device)
        print(f"Epoch {epoch+1} | "
              f"Train loss: {train_losses['total']:.4f} "
              f"(ITC:{train_losses['itc']:.3f} ITM:{train_losses['itm']:.3f} "
              f"ITG:{train_losses['itg']:.3f}) | "
              f"Val ITG: {val_loss:.4f}")

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            save_checkpoint(qformer, decoder.projection, optimizer, epoch,
                          args.save_dir, "best_phase1.pt")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    # Load best phase 1 weights for phase 2
    load_checkpoint(qformer, decoder.projection, f"{args.save_dir}/best_phase1.pt", device)

    # ===== Phase 2: ITG only =====
    print(f"\n{'='*50}")
    print("Phase 2: ITG only, lr=1e-5")
    print(f"{'='*50}")

    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.lr2,
        betas=(0.9, 0.98), weight_decay=0.05,
    )
    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(args.phase2_epochs):
        # ---- Train ----
        qformer.train()
        decoder.projection.train()
        train_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.phase2_epochs}")
        for batch in pbar:
            pixel = batch["pixel_values"].to(device)
            captions = batch["captions"]

            tokens = tokenizer(
                captions, return_tensors="pt", padding="max_length",
                truncation=True, max_length=args.max_caption_len,
            )
            input_ids = tokens["input_ids"].to(device)
            attn_mask = tokens["attention_mask"].to(device)

            with torch.no_grad():
                img_feat = vision(pixel)

            img_query = qformer.forward_image(img_feat)
            itg_result = decoder(img_query, input_ids, attn_mask)
            loss = itg_result["loss"]

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()

            train_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.3f}"})

        train_loss /= len(train_loader)

        val_loss = validate(val_loader, vision, qformer, decoder, tokenizer,
                           args.max_caption_len, device)
        print(f"Epoch {args.phase1_epochs + epoch + 1} | "
              f"Train ITG: {train_loss:.4f} | Val ITG: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            save_checkpoint(qformer, decoder.projection, optimizer,
                          args.phase1_epochs + epoch,
                          args.save_dir, "best_phase2.pt")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping at epoch {args.phase1_epochs + epoch + 1}")
                break

    print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")
    print(f"Checkpoints saved to: {args.save_dir}")


@torch.no_grad()
def validate(loader, vision, qformer, decoder, tokenizer, max_len, device):
    """Compute validation ITG loss."""
    qformer.eval()
    decoder.projection.eval()
    total_loss = 0.0

    for batch in loader:
        pixel = batch["pixel_values"].to(device)
        captions = batch["captions"]

        tokens = tokenizer(
            captions, return_tensors="pt", padding="max_length",
            truncation=True, max_length=max_len,
        )
        input_ids = tokens["input_ids"].to(device)
        attn_mask = tokens["attention_mask"].to(device)

        img_feat = vision(pixel)
        img_query = qformer.forward_image(img_feat)
        result = decoder(img_query, input_ids, attn_mask)
        total_loss += result["loss"].item()

    qformer.train()
    decoder.projection.train()
    return total_loss / len(loader)


def save_checkpoint(qformer, projection, optimizer, epoch, save_dir, filename):
    import os
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, filename)
    torch.save({
        "epoch": epoch,
        "qformer": qformer.state_dict(),
        "projection": projection.state_dict(),
        "optimizer": optimizer.state_dict(),
    }, path)


def load_checkpoint(qformer, projection, path, device):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    qformer.load_state_dict(ckpt["qformer"])
    projection.load_state_dict(ckpt["projection"])
    print(f"Loaded checkpoint from epoch {ckpt['epoch'] + 1}")


if __name__ == "__main__":
    main()
