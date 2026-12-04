"""Create leakage-controlled Weibo21 splits without changing the source files.

Priority is test, then validation, then training. A lower-priority row is
removed if its exact text or any referenced image occurs in a retained row.
Exact duplicate texts inside a split are also removed. Shared images inside
one split are allowed because distinct news posts can reuse an image.
"""

from pathlib import Path
import argparse
from collections import defaultdict
import json

import pandas as pd
from PIL import Image


def images(value):
    return {part.strip() for part in str(value).split("|") if part.strip()}


def has_readable_image(root, paths, cache):
    for relative in paths:
        if relative not in cache:
            try:
                with Image.open(root / relative) as image:
                    image.load()
                cache[relative] = True
            except (OSError, ValueError):
                cache[relative] = False
        if cache[relative]:
            return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ("rumor_images", "nonrumor_images"):
        link = args.output / name
        if not link.exists() and not link.is_symlink() and (args.source / name).is_dir():
            link.symlink_to((args.source / name).resolve(), target_is_directory=True)

    source_records = defaultdict(list)
    for name in ("fake_release_all.json", "real_release_all.json"):
        with (args.source / name).open(encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                source_records[str(record["content"])].append(record)

    seen_text = set()
    seen_images = set()
    readable_cache = {}
    rejected = []
    summary = {}
    for split in ("test", "val", "train"):
        frame = pd.read_excel(args.source / f"{split}_datasets.xlsx")
        kept = []
        split_text = set()
        split_images = set()
        for index, row in frame.iterrows():
            content = str(row["content"])
            paths = images(row["image"])
            records = source_records.get(content, [])
            categories = {str(record["category"]) for record in records}
            reason = None
            if not records:
                reason = "missing_original_category"
            elif any(int(record["label"]) != 1 - int(row["label"]) for record in records):
                reason = "original_label_disagreement"
            elif len(categories) != 1:
                reason = "conflicting_original_categories"
            elif not has_readable_image(args.source, paths, readable_cache):
                reason = "no_readable_image"
            elif content in split_text:
                reason = "duplicate_text_within_split"
            elif content in seen_text:
                reason = "text_shared_with_higher_priority_split"
            elif paths & seen_images:
                reason = "image_shared_with_higher_priority_split"
            if reason:
                rejected.append({"split": split, "source_row": int(index), "reason": reason})
                continue
            kept.append(index)
            split_text.add(content)
            seen_text.add(content)
            split_images.update(paths)
        clean = frame.loc[kept].copy()
        clean["category"] = [next(iter({str(record["category"]) for record in source_records[str(frame.loc[i, "content"]) ]})) for i in kept]
        seen_images.update(split_images)
        clean.to_excel(args.output / f"{split}_datasets.xlsx", index=False)
        summary[split] = {"original": len(frame), "retained": len(clean),
                          "removed": len(frame) - len(clean),
                          "label_counts": {str(k): int(v) for k, v in clean["label"].value_counts().items()}}

    pd.DataFrame(rejected, columns=["split", "source_row", "reason"]).to_csv(
        args.output / "removed_rows.csv", index=False)
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
