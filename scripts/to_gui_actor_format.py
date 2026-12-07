#!/usr/bin/env python
"""Convert IntentLoc Grounding Data (parquet) into the GUI-Actor / IntentLoc training format.

Reads the parquet shards published at ``fansunqi/IntentLoc-Grounding-Data`` (screenshots
embedded), writes the images out as files and emits the JSON list the training code expects:

    {
      "image": "8d3abc7c....jpg",
      "conversations": [
        {"from": "human", "value": "<image>\\n<instruction>"},
        {"from": "gpt", "value": "pyautogui.click(x=0.6312, y=0.3396)",
         "recipient": "os", "end_turn": true,
         "bbox_gt": [x_min, y_min, x_max, y_max]}
      ]
    }

``image`` is a file name relative to ``--output-dir/images``; point ``images_folder`` in the
data config at that directory.

Usage:
    python scripts/to_gui_actor_format.py --output-dir data/intentloc_grounding
    python scripts/to_gui_actor_format.py --parquet-dir data/intentloc_grounding_raw \\
        --output-dir data/intentloc_grounding
    python scripts/to_gui_actor_format.py --output-dir /tmp/ilgd --limit 20   # quick check
"""

import argparse
import glob
import json
import os

from datasets import Image, load_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="fansunqi/IntentLoc-Grounding-Data",
                        help="Hub dataset id (ignored when --parquet-dir is given).")
    parser.add_argument("--parquet-dir", help="Local directory of downloaded parquet shards.")
    parser.add_argument("--output-dir", default="./data/intentloc_grounding")
    parser.add_argument("--json-name", default="intentloc_grounding_data.json")
    parser.add_argument("--language", choices=["zh", "en"], help="Keep only this instruction language.")
    parser.add_argument("--limit", type=int, help="Convert only the first N samples (for a quick check).")
    parser.add_argument("--num-proc", type=int, default=8)
    args = parser.parse_args()

    if args.parquet_dir:
        files = sorted(glob.glob(os.path.join(args.parquet_dir, "**", "*.parquet"), recursive=True))
        if not files:
            raise SystemExit(f"No parquet files under {args.parquet_dir}")
        ds = load_dataset("parquet", data_files=files, split="train", num_proc=args.num_proc)
    else:
        ds = load_dataset(args.repo_id, split="train", num_proc=args.num_proc)
    if args.language:
        ds = ds.filter(lambda r: r["language"] == args.language, num_proc=args.num_proc)
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))
    # Keep the encoded bytes so images are written out unchanged.
    ds = ds.cast_column("image", Image(decode=False))

    image_dir = os.path.join(args.output_dir, "images")
    os.makedirs(image_dir, exist_ok=True)

    samples = []
    for row in ds:
        name = os.path.basename(row["image"]["path"])
        path = os.path.join(image_dir, name)
        if not os.path.exists(path):
            with open(path, "wb") as f:
                f.write(row["image"]["bytes"])
        x, y = row["click_normalized"]
        samples.append({
            "image": name,
            "conversations": [
                {"from": "human", "value": "<image>\n" + row["instruction"]},
                {
                    "from": "gpt",
                    "value": f"pyautogui.click(x={x:.4f}, y={y:.4f})",
                    "recipient": "os",
                    "end_turn": True,
                    "bbox_gt": row["bbox_normalized_xyxy"],
                },
            ],
        })

    json_path = os.path.join(args.output_dir, args.json_name)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False)
    print(f"Wrote {len(samples)} samples to {json_path}")
    print(f"Images are in {image_dir}")


if __name__ == "__main__":
    main()
