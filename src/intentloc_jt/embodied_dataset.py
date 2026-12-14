"""Referring-expression grounding (REG) dataset for natural images.

Reads the Embodied-R1 parquet format used by RoboRefIt and RefCOCO, where each
row carries an embedded image, a referring expression and a segmentation polygon
in original-image pixels:

    {"id": ..., "problem": "<image>\\nProvide one or more points ... the red cup",
     "answer": "<type>point_rec</type>{\\"segmentation\\": [[x, y], ...]}",
     "images": [<encoded image>], "data_type": "point_rec"}

The polygon becomes the target patch distribution (uniform over the patches it
covers), and its representative point is used for the Gaussian target variant
and for the placeholder click coordinates.
"""

import io
import json
import math
import os
import random
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml
from PIL import Image

from intentloc_jt.constants import REG_SYSTEM_MESSAGE
from intentloc_jt.dataset import GroundingDataset
from intentloc_jt.utils import rank0_print


def decode_embedded_image(value) -> Image.Image:
    """Decode a parquet-embedded image into RGB."""
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            return Image.open(io.BytesIO(value["bytes"])).convert("RGB")
        if value.get("path"):
            return Image.open(value["path"]).convert("RGB")
    if isinstance(value, (bytes, bytearray)):
        return Image.open(io.BytesIO(value)).convert("RGB")
    raise ValueError(f"Unsupported embedded image value: {type(value)}")


def parse_segmentation_polygon(answer: str) -> List[List[float]]:
    """Extract the segmentation polygon from a ``point_rec`` answer.

    A few RoboRefIt rows store two opposite bbox corners under the same key;
    those are expanded into a rectangle instead of being dropped.
    """
    match = re.search(r"<type>(.*?)</type>", answer, re.DOTALL)
    if match is None or match.group(1).strip() != "point_rec":
        raise ValueError(f"Expected a point_rec answer, got: {answer[:80]}")
    polygon = json.loads(answer[match.end():].strip()).get("segmentation")
    if isinstance(polygon, list) and len(polygon) == 2:
        (x1, y1), (x2, y2) = polygon
        x_min, x_max = sorted((x1, x2))
        y_min, y_max = sorted((y1, y2))
        polygon = [[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]]
    if not isinstance(polygon, list) or len(polygon) < 3:
        raise ValueError("Answer does not contain a valid segmentation polygon.")
    return polygon


def polygon_bbox(polygon) -> List[float]:
    xs = [float(p[0]) for p in polygon]
    ys = [float(p[1]) for p in polygon]
    return [min(xs), min(ys), max(xs), max(ys)]


def representative_point(polygon, width: int, height: int) -> Tuple[float, float]:
    """A point inside the polygon, normalized to [0, 1].

    The centroid is used when it falls inside the polygon (the common case);
    otherwise the polygon is rasterized and the covered pixel closest to the
    centroid is chosen, so concave shapes still get an interior point.
    """
    xs = [float(p[0]) for p in polygon]
    ys = [float(p[1]) for p in polygon]
    cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
    if not _point_in_polygon(cx, cy, polygon):
        mask = Image.new("L", (width, height), 0)
        from PIL import ImageDraw

        ImageDraw.Draw(mask).polygon([(float(p[0]), float(p[1])) for p in polygon], outline=1, fill=1)
        covered = mask.load()
        best, best_distance = None, None
        x_lo, x_hi = max(0, int(min(xs))), min(width - 1, int(math.ceil(max(xs))))
        y_lo, y_hi = max(0, int(min(ys))), min(height - 1, int(math.ceil(max(ys))))
        for y in range(y_lo, y_hi + 1):
            for x in range(x_lo, x_hi + 1):
                if covered[x, y]:
                    distance = (x - cx) ** 2 + (y - cy) ** 2
                    if best_distance is None or distance < best_distance:
                        best, best_distance = (x + 0.5, y + 0.5), distance
        if best is not None:
            cx, cy = best
    return (
        min(1 - 1e-3, max(1e-3, cx / width)),
        min(1 - 1e-3, max(1e-3, cy / height)),
    )


def _point_in_polygon(x: float, y: float, polygon) -> bool:
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = float(polygon[i][0]), float(polygon[i][1])
        x2, y2 = float(polygon[(i + 1) % n][0]), float(polygon[(i + 1) % n][1])
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1:
            inside = not inside
    return inside


_INSTRUCTION_PREFIX = (
    "Provide one or more points coordinate of objects region this sentence describes:"
)


def clean_instruction(problem: str) -> str:
    """Strip the dataset's boilerplate, leaving the referring expression."""
    text = problem.replace("<image>", "", 1).strip()
    if text.lower().startswith(_INSTRUCTION_PREFIX.lower()):
        text = text[len(_INSTRUCTION_PREFIX):].strip()
    return text.split("The results are presented in a format", 1)[0].strip()


def load_embodied_config(data_path: str) -> List[str]:
    """Resolve a YAML list of parquet shards (environment variables expanded)."""
    if data_path.endswith((".yaml", ".yml")):
        with open(data_path) as f:
            entries = yaml.safe_load(f)["datasets"]
        return [os.path.expandvars(entry["parquet_path"]) for entry in entries]
    return [os.path.expandvars(p.strip()) for p in data_path.split(",")]


class EmbodiedREGDataset(GroundingDataset):
    """REG training set backed by Embodied-R1 parquet shards."""

    def __init__(self, data_path: str, tokenizer, processor, data_args):
        # Deliberately skips GroundingDataset.__init__ (JSON/image-folder loading).
        from datasets import load_dataset

        from intentloc_jt.constants import ADDITIONAL_SPECIAL_TOKENS, PLACEHOLDER_END_TOKEN

        self.tokenizer = tokenizer
        self.processor = processor
        self.data_args = data_args
        self.placeholder_end_token_id = tokenizer.convert_tokens_to_ids(PLACEHOLDER_END_TOKEN)
        for token in ADDITIONAL_SPECIAL_TOKENS:
            if len(tokenizer.encode(token)) != 1:
                raise ValueError(f"Special token {token} is missing from the tokenizer vocabulary.")

        files = load_embodied_config(data_path)
        rank0_print(f"Loading REG parquet shards: {files}")
        self.dataset = load_dataset("parquet", data_files=files, split="train")
        rank0_print(f"Total: {len(self.dataset)} REG samples")

    def __len__(self) -> int:
        return len(self.dataset)

    @property
    def modality_lengths(self) -> List[int]:
        # Every REG sample is one image plus a short expression, so the
        # length-grouped sampler has nothing to separate here.
        return [1200] * len(self.dataset)

    def __getitem__(self, i) -> Dict[str, np.ndarray]:
        for _ in range(100):
            try:
                item = self._get_item(i)
            except Exception as e:
                rank0_print(f"[embodied-dataset] failed on sample {i}: {e!r}; resampling")
                item = None
            if item is not None:
                return item
            i = random.randint(0, len(self.dataset) - 1)
        raise RuntimeError("Too many consecutive invalid REG samples.")

    def _get_item(self, i: int) -> Optional[Dict[str, np.ndarray]]:
        row = self.dataset[int(i)]
        images = row["images"]
        if not isinstance(images, list) or len(images) != 1:
            raise ValueError(f"REG expects exactly one image, got {len(images)}")
        image = decode_embedded_image(images[0])
        polygon = parse_segmentation_polygon(row["answer"])
        point_x, point_y = representative_point(polygon, image.width, image.height)

        conversations = [
            {"from": "human", "value": f"<image>\n{clean_instruction(row['problem'])}"},
            {
                "from": "gpt",
                "value": f"pyautogui.click(x={point_x:.6f}, y={point_y:.6f})",
                "recipient": "os",
                "end_turn": True,
                "polygon_gt": polygon,
            },
        ]
        item = self._preprocess(conversations, [image], system_message=REG_SYSTEM_MESSAGE)

        merge = self.processor.image_processor.merge_size
        n_image_tokens = int(np.prod(item["image_grid_thw"][0])) // (merge * merge)
        if len(item["input_ids"]) + n_image_tokens > self.tokenizer.model_max_length:
            rank0_print(f"[embodied-dataset] skip sample {i}: longer than model_max_length")
            return None
        # Normalized target point, used by the Gaussian patch target.
        item["points"] = np.asarray([[point_x, point_y]], dtype=np.float32)
        return item
