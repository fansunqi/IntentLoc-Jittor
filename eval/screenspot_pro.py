"""ScreenSpot-Pro evaluation for IntentLoc-GUI (Jittor).

Usage:
    python eval/screenspot_pro.py \
        --model_name_or_path <checkpoint> \
        --data_path <ScreenSpot-Pro root containing images/ and annotations/all.json> \
        --save_path results/screenspot_pro
"""

import argparse
import json
import os

import jittor as jt
from PIL import Image
from tqdm import tqdm

from intentloc_jt.inference import load_model, locate

GROUPS = ["Dev", "Creative", "CAD", "Scientific", "Office", "OS"]
UI_TYPES = ["text", "icon"]
METRICS = ["hit_top1", "overlap_top1", "hit_topk", "overlap_topk"]
PATCH_SIZE = 14  # Qwen2.5-VL ViT patch size, used for the "overlap" metrics


def normalize_bbox(bbox, width, height):
    x1, y1, x2, y2 = bbox
    if all(0 <= v <= 1 for v in bbox):
        return [x1, y1, x2, y2]
    return [x1 / width, y1 / height, x2 / width, y2 / height]


def boxes_overlap(a, b):
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def evaluate(model, processor, examples, image_dir, topk, resize_to_pixels, activation_threshold):
    results = []
    for example in tqdm(examples):
        width, height = example["img_size"]
        gt = normalize_bbox(example["bbox"], width, height)
        image = Image.open(os.path.join(image_dir, example["img_filename"]))
        resized = None
        if resize_to_pixels and width * height != resize_to_pixels:
            ratio = (resize_to_pixels / (width * height)) ** 0.5
            resized = [int(width * ratio), int(height * ratio)]
            image = image.resize(resized)

        pred = locate(model, processor, image, example["instruction"], topk=topk,
                      activation_threshold=activation_threshold)
        points = pred["points"]
        record = {
            key: example[key]
            for key in ("id", "img_filename", "ui_type", "group", "platform", "application", "instruction", "img_size")
        }
        record.update(bbox_x1y1x2y2=gt, img_size_resized=resized, topk_points=points,
                      crosshairs=pred["crosshairs"], hit_top1=0, overlap_top1=0, hit_topk=0, overlap_topk=0)

        dx, dy = PATCH_SIZE / width, PATCH_SIZE / height
        for rank, (px, py) in enumerate(points):
            hit = gt[0] <= px <= gt[2] and gt[1] <= py <= gt[3]
            overlap = boxes_overlap([px - dx, py - dy, px + dx, py + dy], gt)
            if rank == 0:
                record["hit_top1"], record["overlap_top1"] = int(hit), int(overlap)
            record["hit_topk"] = max(record["hit_topk"], int(hit))
            record["overlap_topk"] = max(record["overlap_topk"], int(overlap))
        results.append(record)
    return results


def summarize(results):
    def mean(rows, key):
        return sum(r[key] for r in rows) / len(rows) if rows else None

    columns = {}
    for group in GROUPS:
        rows = [r for r in results if r["group"] == group]
        for ui in UI_TYPES:
            columns[f"{group}-{ui}"] = [r for r in rows if r["ui_type"] == ui]
        columns[f"{group}-avg"] = rows
    for ui in UI_TYPES:
        columns[f"All-{ui}"] = [r for r in results if r["ui_type"] == ui]
    columns["All-avg"] = results

    def fmt(v):
        return "N/A" if v is None else f"{v * 100:.2f}"

    lines = ["\t".join([""] + list(columns))]
    for metric in METRICS:
        lines.append("\t".join([metric] + [fmt(mean(rows, metric)) for rows in columns.values()]))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--save_path", default="results/screenspot_pro")
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--resize_to_pixels", type=int, default=3200 * 1800,
                        help="Resize every screenshot to this many pixels before inference (<=0 disables).")
    parser.add_argument("--activation_threshold", type=float, default=0.3)
    parser.add_argument("--max_samples", type=int, default=None, help="Evaluate only the first N examples.")
    args = parser.parse_args()

    with open(os.path.join(args.data_path, "annotations", "all.json")) as f:
        examples = json.load(f)
    if args.max_samples:
        examples = examples[: args.max_samples]
    os.makedirs(args.save_path, exist_ok=True)

    model, processor = load_model(args.model_name_or_path)
    results = evaluate(model, processor, examples, os.path.join(args.data_path, "images"), args.topk,
                       args.resize_to_pixels if args.resize_to_pixels > 0 else None, args.activation_threshold)
    with open(os.path.join(args.save_path, "predictions.json"), "w") as f:
        json.dump(results, f)
    table = summarize(results)
    with open(os.path.join(args.save_path, "metrics.tsv"), "w") as f:
        f.write(table)
    print(table)
    print(f"ScreenSpot-Pro accuracy (hit@1): {100 * sum(r['hit_top1'] for r in results) / len(results):.2f}")


if __name__ == "__main__":
    with jt.no_grad():
        main()
