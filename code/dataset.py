"""
Flickr8k subset dataset loader for Mini-BLIP2.
Loads 200 images from data/Images_200/ with captions from data/captions.txt.
"""

import os
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms


class Flickr8kDataset(Dataset):
    def __init__(
        self,
        data_dir: str | None = None,
        split: str = "train",
        image_size: int = 224,
    ):
        if data_dir is None:
            data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
        self.data_dir = os.path.abspath(data_dir)
        self.image_dir = os.path.join(self.data_dir, "Images_200")
        self.captions_file = os.path.join(self.data_dir, "captions.txt")

        self.transform = self._build_transform(image_size, is_train=(split == "train"))

        # Parse captions: comma-separated (image,caption), header row skipped
        self.samples = []
        with open(self.captions_file, "r", encoding="utf-8") as f:
            lines = f.read().strip().split("\n")
        for line in lines[1:]:  # skip header
            line = line.strip()
            if not line:
                continue
            parts = line.split(",", 1)  # split only on first comma (captions may contain commas)
            if len(parts) != 2:
                continue
            image_name, caption = parts
            image_path = os.path.join(self.image_dir, image_name)
            self.samples.append((image_path, caption.strip()))

        # Collect unique image paths for splitting
        unique_images = sorted(set(p for p, _ in self.samples))
        n = len(unique_images)
        if split == "train":
            self.image_set = set(unique_images[: int(n * 0.8)])
        elif split == "val":
            self.image_set = set(unique_images[int(n * 0.8) :])
        else:
            self.image_set = set(unique_images)

        # Filter samples by split
        self.samples = [
            (p, c) for p, c in self.samples if p in self.image_set
        ]

    @staticmethod
    def _build_transform(image_size: int, is_train: bool):
        if is_train:
            return transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.48145466, 0.4578275, 0.40821073],
                    std=[0.26862954, 0.26130258, 0.27577711],
                ),
            ])
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711],
            ),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_path, caption = self.samples[idx]
        image = Image.open(image_path).convert("RGB")
        pixel_values = self.transform(image)
        return {
            "pixel_values": pixel_values,
            "caption": caption,
            "image_path": image_path,
        }


def collate_fn(batch):
    """Custom collate: images to tensor, captions stay as list."""
    pixel_values = torch.stack([item["pixel_values"] for item in batch])
    captions = [item["caption"] for item in batch]
    image_paths = [item["image_path"] for item in batch]
    return {
        "pixel_values": pixel_values,
        "captions": captions,
        "image_paths": image_paths,
    }


if __name__ == "__main__":
    # Quick smoke test
    train_ds = Flickr8kDataset(split="train")
    val_ds = Flickr8kDataset(split="val")
    print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")

    sample = train_ds[0]
    print(f"Image shape: {sample['pixel_values'].shape}")
    print(f"Caption: {sample['caption']}")
