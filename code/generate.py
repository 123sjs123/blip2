"""
Caption generation script for trained Mini-BLIP2.
Loads the best checkpoint and generates captions for test images.
"""

import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import sys
import torch
import argparse
from PIL import Image
from torchvision import transforms
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))

from vision_encoder import FrozenVisionEncoder
from qformer import MiniQFormer
from language_decoder import FrozenLanguageDecoder


def load_model(checkpoint_path: str, device: torch.device):
    """Load all components and restore checkpoint weights."""
    print("Loading models...")

    vision = FrozenVisionEncoder().to(device)
    qformer = MiniQFormer().to(device)
    decoder = FrozenLanguageDecoder().to(device)

    # Load checkpoint
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    qformer.load_state_dict(ckpt["qformer"])
    decoder.projection.load_state_dict(ckpt["projection"])
    print(f"Loaded checkpoint from epoch {ckpt['epoch'] + 1}")

    vision.eval()
    qformer.eval()
    decoder.opt.eval()

    return vision, qformer, decoder


def load_image(image_path: str, image_size: int = 224) -> torch.Tensor:
    """Load and preprocess a single image."""
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.48145466, 0.4578275, 0.40821073],
            std=[0.26862954, 0.26130258, 0.27577711],
        ),
    ])
    image = Image.open(image_path).convert("RGB")
    return transform(image).unsqueeze(0)  # (1, 3, 224, 224)


@torch.no_grad()
def generate_caption(
    vision: FrozenVisionEncoder,
    qformer: MiniQFormer,
    decoder: FrozenLanguageDecoder,
    pixel_values: torch.Tensor,
    tokenizer,
    max_length: int = 32,
    num_beams: int = 3,
) -> str:
    """Generate a caption for a single image."""
    img_feat = vision(pixel_values)
    query_out = qformer.forward_image(img_feat)
    captions = decoder.generate(query_out, tokenizer, max_length=max_length, num_beams=num_beams)
    return captions[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="./checkpoints/best_phase2.pt")
    parser.add_argument("--image", type=str, default=None, help="Single image path")
    parser.add_argument("--num_samples", type=int, default=5, help="Number of val samples to show")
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

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained("facebook/opt-125m")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load models
    vision, qformer, decoder = load_model(args.checkpoint, device)

    if args.image:
        # Single image inference
        print(f"\nImage: {args.image}")
        pixel = load_image(args.image).to(device)
        caption = generate_caption(vision, qformer, decoder, pixel, tokenizer)
        print(f"Generated: {caption}")
        return

    # Batch evaluation on val set
    from dataset import Flickr8kDataset

    val_ds = Flickr8kDataset(split="val")
    print(f"\n{'='*60}")
    print(f"Evaluating on {args.num_samples} validation samples")
    print(f"{'='*60}")

    # Collect all captions per unique image
    image_captions = {}  # img_path → [(caption, idx)]
    for i in range(len(val_ds)):
        sample = val_ds[i]
        img_path = sample["image_path"]
        if img_path not in image_captions:
            image_captions[img_path] = []
        image_captions[img_path].append(sample["caption"])

    # Show N unique images
    shown = 0
    for img_path, captions in image_captions.items():
        if shown >= args.num_samples:
            break
        pixel = load_image(img_path).to(device)
        gen_caption = generate_caption(vision, qformer, decoder, pixel, tokenizer)
        print(f"\n--- Sample {shown + 1} ---")
        print(f"Image:     {os.path.basename(img_path)}")
        for i, cap in enumerate(captions):
            marker = "GT" if i == 0 else "  "
            print(f"{marker}[{i+1}]:     {cap}")
        print(f"Generated: {gen_caption}")
        shown += 1


if __name__ == "__main__":
    main()
