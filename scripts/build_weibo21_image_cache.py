"""Build row-aligned MAE and CN-CLIP image tensors for cleaned Weibo21."""

import argparse
import csv
import json
import pickle
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from cn_clip.clip.utils import image_transform


MAE_TRANSFORM = transforms.Compose([
    transforms.Resize(256, interpolation=InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])
CLIP_TRANSFORM = image_transform(224)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "test", "all"), default="all")
    parser.add_argument("--allow-missing", action="store_true",
                        help="Use a black RGB placeholder for unreadable images and record rows")
    args = parser.parse_args()
    splits = ("train", "val", "test") if args.split == "all" else (args.split,)
    for split in splits:
        frame = pd.read_excel(args.root / f"{split}_datasets.xlsx")
        mae = torch.empty((len(frame), 3, 224, 224), dtype=torch.float32)
        clip = torch.empty_like(mae)
        substitutions = []
        unreadable = []
        for i, value in enumerate(frame["image"]):
            # The source uses | for multiple images. Prefer the first readable one.
            candidates = [part.strip() for part in str(value).split("|") if part.strip()]
            for relative in candidates:
                path = args.root / relative
                try:
                    with Image.open(path) as opened:
                        rgb = opened.convert("RGB")
                        mae[i] = MAE_TRANSFORM(rgb)
                        clip[i] = CLIP_TRANSFORM(rgb)
                    if relative != candidates[0]:
                        substitutions.append((i, candidates[0], relative))
                    break
                except (OSError, ValueError):
                    continue
            else:
                unreadable.append((i, "|".join(candidates)))
                if args.allow_missing:
                    rgb = Image.new("RGB", (224, 224), (0, 0, 0))
                    mae[i] = MAE_TRANSFORM(rgb)
                    clip[i] = CLIP_TRANSFORM(rgb)
            if (i + 1) % 500 == 0 or i + 1 == len(frame):
                print(f"{split}: {i + 1}/{len(frame)}", flush=True)
        if unreadable and not args.allow_missing:
            print(f"{split}: {len(unreadable)} rows have no readable image: {unreadable[:5]}", flush=True)
            raise RuntimeError("Cannot write cache with unreadable image rows")
        (args.root / f"{split}_missing_images.json").write_text(
            json.dumps([{"row": row, "image": image} for row, image in unreadable],
                       ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        with (args.root / f"{split}_image_substitutions.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("row", "first_image", "used_image"))
            writer.writerows(substitutions)
        print(f"{split}: used alternate images for {len(substitutions)} rows", flush=True)
        for suffix, tensor in (("loader", mae), ("clip_loader", clip)):
            output = args.root / f"{split}_{suffix}.pkl"
            temporary = output.with_suffix(".pkl.tmp")
            with temporary.open("wb") as handle:
                pickle.dump(tensor, handle, protocol=pickle.HIGHEST_PROTOCOL)
            temporary.replace(output)
            print(f"wrote {output} {tuple(tensor.shape)}", flush=True)


if __name__ == "__main__":
    main()
