#!/usr/bin/env python
"""RoboRefIt evaluation for IntentLoc-Embodied (Jittor).

RoboRefIt is a robotic referring-expression grounding benchmark of cluttered
indoor scenes. A prediction counts as correct when the predicted point falls
inside the target region, following the Embodied-R1 protocol.

The official 2K test split is two parquet shards of 1,000 samples each:

    python eval/roborefit.py --model_name_or_path <checkpoint> \
        --data_file <root>/test-00000-of-00002.parquet,<root>/test-00001-of-00002.parquet \
        --save_path results/roborefit

Screenshots are NOT resized here: unlike the GUI benchmarks, the images are
passed at their native resolution, bounded by the processor's ``max_pixels``.
"""

import argparse
import json
import os

import jittor as jt
from datasets import load_dataset
from tqdm import tqdm

from intentloc_jt.constants import REG_SYSTEM_MESSAGE
from intentloc_jt.embodied_dataset import (
    clean_instruction,
    decode_embedded_image,
    parse_segmentation_polygon,
    polygon_bbox,
)
from intentloc_jt.inference import load_model, locate


def prepare_sample(sample):
    """Normalize the official RoboRefIt and Embodied-R1 parquet layouts.

    Official rows carry ``image``/``question``/``bbox`` (pixels); Embodied-R1
    rows carry ``images``/``problem``/``answer``, where the box is derived from
    the segmentation polygon.
    """
    if "image" in sample:
        image = sample["image"].convert("RGB")
        instruction = sample.get("question", sample.get("ref_exp"))
        bbox = sample["bbox"]
        sample_id = sample.get("question_id", sample.get("id"))
    else:
        image = decode_embedded_image(sample["images"][0])
        instruction = clean_instruction(sample["problem"])
        bbox = polygon_bbox(parse_segmentation_polygon(sample["answer"]))
        sample_id = sample.get("id")
    return image, instruction, bbox, sample_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--data_file", required=True,
                        help="Comma-separated local parquet shards of the test split.")
    parser.add_argument("--save_path", default="results/roborefit")
    parser.add_argument("--activation_threshold", type=float, default=0.3)
    parser.add_argument("--max_samples", type=int, help="Evaluate only the first N samples.")
    parser.add_argument("--attn_implementation", default=None,
                        help="Accepted for CLI compatibility with the PyTorch implementation; "
                             "ignored here (Jittor has a single attention kernel, see ops.attention).")
    args = parser.parse_args()

    data_files = [path.strip() for path in args.data_file.split(",")]
    dataset = load_dataset("parquet", data_files=data_files, split="train")
    if args.max_samples:
        dataset = dataset.select(range(min(args.max_samples, len(dataset))))
    os.makedirs(args.save_path, exist_ok=True)

    model, processor = load_model(args.model_name_or_path)

    results = []
    for sample in tqdm(dataset, desc="RoboRefIt"):
        image, instruction, raw_bbox, sample_id = prepare_sample(sample)
        x1, y1, x2, y2 = raw_bbox
        bbox = [x1 / image.width, y1 / image.height, x2 / image.width, y2 / image.height]
        pred = locate(model, processor, image, instruction, topk=1,
                      activation_threshold=args.activation_threshold,
                      system_message=REG_SYSTEM_MESSAGE)
        point = pred["points"][0] if pred["points"] else None
        hit = int(point is not None and bbox[0] <= point[0] <= bbox[2] and bbox[1] <= point[1] <= bbox[3])
        results.append({
            "id": sample_id,
            "instruction": instruction,
            "bbox": bbox,
            "point": point,
            "hit_top1": hit,
            "crosshairs": pred["crosshairs"],
        })

    hits = sum(r["hit_top1"] for r in results)
    metrics = {
        "samples": len(results),
        "accuracy": hits / len(results) if results else 0.0,
        "points_in_bbox": hits,
    }
    with open(os.path.join(args.save_path, "predictions.json"), "w") as f:
        json.dump({"metrics": metrics, "results": results}, f, indent=2)
    print(json.dumps(metrics, indent=2))
    print(f"\nRoboRefIt accuracy: {100 * metrics['accuracy']:.2f} ({hits}/{len(results)})")


if __name__ == "__main__":
    with jt.no_grad():
        main()
