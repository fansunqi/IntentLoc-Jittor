"""Minimal IntentLoc-GUI inference example (Jittor).

    PYTHONPATH=src python examples/inference_demo.py \
        --model <checkpoint> --image screenshot.png --instruction "open the settings menu"
"""

import argparse

from PIL import Image, ImageDraw

from intentloc_jt.inference import load_model, locate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--output", default="prediction.png")
    args = parser.parse_args()

    model, processor = load_model(args.model)
    image = Image.open(args.image).convert("RGB")
    pred = locate(model, processor, image, args.instruction, topk=3)

    w, h = image.size
    x, y = pred["points"][0]
    print(f"click at ({x * w:.0f}, {y * h:.0f}) px  |  normalized ({x:.4f}, {y:.4f})")
    for layer, (cx, cy) in enumerate(pred["crosshairs"], start=1):
        print(f"  crosshair of decoder layer {layer}: ({cx:.4f}, {cy:.4f})")

    draw = ImageDraw.Draw(image)
    for layer, (cx, cy) in enumerate(pred["crosshairs"], start=1):
        draw.text((cx * w + 6, cy * h - 6), f"C{layer}", fill="orange")
        draw.ellipse([cx * w - 5, cy * h - 5, cx * w + 5, cy * h + 5], outline="orange", width=2)
    r = max(6, w // 200)
    draw.ellipse([x * w - r, y * h - r, x * w + r, y * h + r], outline="red", width=3)
    image.save(args.output)
    print(f"saved visualization to {args.output}")


if __name__ == "__main__":
    main()
