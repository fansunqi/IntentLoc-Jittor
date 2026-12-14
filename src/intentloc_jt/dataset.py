"""Grounding SFT dataset.

Each JSON sample follows the GUI-Actor data format::

    {
      "image": "relative/or/absolute/path.png",
      "conversations": [
        {"from": "human", "value": "<image> click the search button"},
        {"from": "gpt", "value": "pyautogui.click(x=0.6312, y=0.3396)",
         "recipient": "os", "end_turn": true,
         "bbox_gt": [x_min, y_min, x_max, y_max]}          # normalized to [0, 1]
      ]
    }

Click coordinates in assistant turns are replaced by the placeholder tokens; the
patches intersecting ``bbox_gt`` form the target patch distribution (Eq. 6).
"""

import ast
import copy
import json
import math
import os
import random
import re
from typing import Dict, List, Optional, Sequence

import numpy as np
import yaml
from PIL import Image, ImageDraw

from intentloc_jt.vision_process import process_vision_info, smart_resize
from intentloc_jt.constants import (
    ACTION_PATTERNS_XY,
    ADDITIONAL_SPECIAL_TOKENS,
    ASSISTANT_TEMPLATE,
    CHAT_TEMPLATE,
    DEFAULT_IMAGE_TOKEN,
    GROUNDING_SYSTEM_MESSAGE,
    IGNORE_INDEX,
    PLACEHOLDER_END_TOKEN,
    PLACEHOLDER_START_TOKEN,
    PLACEHOLDER_TOKEN,
)
from intentloc_jt.utils import rank0_print

_PLACEHOLDER = f"{PLACEHOLDER_START_TOKEN}{PLACEHOLDER_TOKEN}{PLACEHOLDER_END_TOKEN}"


def replace_coordinates_with_placeholders(text: str):
    """Replace click/drag coordinates by placeholder tokens.

    Returns the new text and the list of (x, y) points in [0, 1], in order of appearance.
    """
    eps = 0.001

    def clamp(c: float) -> float:
        if abs(c) < eps:
            return eps
        if abs(c - 1) < eps:
            return 1 - eps
        return c

    matches = []
    for pattern in ACTION_PATTERNS_XY:
        for m in re.finditer(pattern, text):
            matches.append((m.start(), m.groups()))
        replacement = _PLACEHOLDER if pattern == ACTION_PATTERNS_XY[0] else f"{_PLACEHOLDER}, {_PLACEHOLDER}"
        text = re.sub(pattern, replacement, text)

    points = []
    for _, groups in sorted(matches, key=lambda m: m[0]):
        values = [clamp(ast.literal_eval(g)) for g in groups]
        points.extend(zip(values[0::2], values[1::2]))
    return text, points


def patch_labels_from_bbox(image_processor, image_grid_thw: np.ndarray, bbox) -> np.ndarray:
    """Binary mask over merged patches that intersect the normalized ``bbox``."""
    patch_size = image_processor.patch_size
    merge_patch = patch_size * image_processor.merge_size
    h = int(image_grid_thw[-1, 1]) * patch_size
    w = int(image_grid_thw[-1, 2]) * patch_size
    x_min, y_min = max(0.0, bbox[0] * w), max(0.0, bbox[1] * h)
    x_max, y_max = min(w, bbox[2] * w), min(h, bbox[3] * h)
    grid_h, grid_w = h // merge_patch, w // merge_patch

    mask = np.zeros(grid_h * grid_w, dtype=np.float32)
    for y_idx in range(grid_h):
        for x_idx in range(grid_w):
            px0, py0 = x_idx * merge_patch, y_idx * merge_patch
            px1, py1 = px0 + merge_patch, py0 + merge_patch
            if not (px1 <= x_min or px0 >= x_max or py1 <= y_min or py0 >= y_max):
                mask[y_idx * grid_w + x_idx] = 1
    return mask


def patch_labels_from_polygon(image_processor, image_grid_thw: np.ndarray, polygon,
                              original_size) -> np.ndarray:
    """Binary mask over merged patches whose center lies inside ``polygon``.

    ``polygon`` is a list of (x, y) vertices in the pixels of the *original*
    image, as stored by segmentation annotations. If the polygon is so small
    that it contains no patch center, the patch nearest its centroid is used so
    that every target still has a valid probability distribution.
    """
    if not polygon or len(polygon) < 3:
        raise ValueError("A segmentation polygon needs at least three vertices.")
    patch_size = image_processor.patch_size
    merge_patch = patch_size * image_processor.merge_size
    h = int(image_grid_thw[-1, 1]) * patch_size
    w = int(image_grid_thw[-1, 2]) * patch_size
    grid_h, grid_w = h // merge_patch, w // merge_patch
    orig_w, orig_h = original_size
    scale_x, scale_y = w / orig_w, h / orig_h

    # Rasterize at merged-patch resolution: raster pixel (x, y) is the center of patch (x, y).
    grid_polygon = [
        (float(px) * scale_x / merge_patch - 0.5, float(py) * scale_y / merge_patch - 0.5)
        for px, py in polygon
    ]
    raster = Image.new("L", (grid_w, grid_h), 0)
    ImageDraw.Draw(raster).polygon(grid_polygon, outline=1, fill=1)
    mask = np.asarray(raster, dtype=np.float32).reshape(-1).copy()

    if mask.sum() == 0:
        cx = sum(p[0] for p in grid_polygon) / len(grid_polygon)
        cy = sum(p[1] for p in grid_polygon) / len(grid_polygon)
        x_idx = min(grid_w - 1, max(0, int(round(cx))))
        y_idx = min(grid_h - 1, max(0, int(round(cy))))
        mask[y_idx * grid_w + x_idx] = 1.0
    return mask


def patch_labels_from_point(image_processor, image, point) -> np.ndarray:
    """Fallback when no ``bbox_gt`` is given: one-hot on the patch containing the point."""
    merge_patch = image_processor.patch_size * image_processor.merge_size
    orig_w, orig_h = image.size
    h, w = smart_resize(orig_h, orig_w, factor=merge_patch)
    grid_w = w // merge_patch
    mask = np.zeros((h // merge_patch) * grid_w, dtype=np.float32)
    mask[math.floor(point[1] * h / merge_patch) * grid_w + math.floor(point[0] * w / merge_patch)] = 1
    return mask


def load_data_config(data_path: str):
    """Load samples from a YAML mixture config or a single JSON file.

    YAML format (environment variables such as ``$GUI_ACTOR_DATA`` are expanded)::

        datasets:
          - json_path: ${GUI_ACTOR_DATA}/wave_ui_bbox.json
            images_folder: ${GUI_ACTOR_DATA}/Wave-UI/images_fixed/
            sampling_strategy: all          # all | first:N | end:N | random:N | random:P%
    """
    samples, image_folders = [], []
    if data_path.endswith(".yaml") or data_path.endswith(".yml"):
        with open(data_path) as f:
            entries = yaml.safe_load(f)["datasets"]
    else:
        entries = [{"json_path": data_path, "images_folder": ""}]

    for entry in entries:
        json_path = os.path.expandvars(entry["json_path"])
        images_folder = os.path.expandvars(entry.get("images_folder") or "")
        strategy = entry.get("sampling_strategy", "all")
        if json_path.endswith(".jsonl"):
            with open(json_path) as f:
                data = [json.loads(line) for line in f if line.strip()]
        else:
            with open(json_path) as f:
                data = json.load(f)
        if ":" in strategy:
            strategy, number = strategy.split(":")
            n = math.ceil(int(number[:-1]) * len(data) / 100) if number.endswith("%") else int(number)
            if strategy == "first":
                data = data[:n]
            elif strategy == "end":
                data = data[-n:]
            elif strategy == "random":
                random.shuffle(data)
                data = data[:n]
            else:
                raise ValueError(f"Unknown sampling strategy: {strategy}")
        rank0_print(f"Loaded {len(data)} samples from {json_path} ({entry.get('sampling_strategy', 'all')})")
        samples.extend(data)
        image_folders.extend([images_folder] * len(data))
    rank0_print(f"Total: {len(samples)} samples")
    return samples, image_folders


class GroundingDataset:
    def __init__(self, data_path: str, tokenizer, processor, data_args):
        super().__init__()
        self.tokenizer = tokenizer
        self.processor = processor
        self.data_args = data_args
        self.samples, self.image_folders = load_data_config(data_path)
        self.placeholder_end_token_id = tokenizer.convert_tokens_to_ids(PLACEHOLDER_END_TOKEN)
        for token in ADDITIONAL_SPECIAL_TOKENS:
            if len(tokenizer.encode(token)) != 1:
                raise ValueError(f"Special token {token} is missing from the tokenizer vocabulary.")

    def __len__(self):
        return len(self.samples)

    @property
    def modality_lengths(self) -> List[int]:
        """Approximate lengths used by the length-grouped sampler."""
        lengths = []
        for sample in self.samples:
            text_len = sum(len(conv["value"].split()) for conv in sample["conversations"])
            if "image" in sample:
                n_images = len(sample["image"]) if isinstance(sample["image"], list) else 1
                lengths.append(text_len + 1200 * n_images)
            else:
                lengths.append(-text_len)
        return lengths

    def __getitem__(self, i) -> Dict[str, np.ndarray]:
        for _ in range(100):
            try:
                item = self._get_item(i)
            except Exception as e:  # corrupted image, malformed sample, ...
                rank0_print(f"[dataset] failed to load sample {i}: {e!r}; resampling")
                item = None
            if item is not None:
                return item
            i = random.randint(0, len(self.samples) - 1)
        raise RuntimeError("Too many consecutive invalid samples.")

    def _get_item(self, i: int) -> Optional[Dict[str, np.ndarray]]:
        sample = self.samples[i]
        if "image" not in sample:
            raise ValueError("Every grounding sample needs an image.")
        image_files = sample["image"] if isinstance(sample["image"], list) else [sample["image"]]
        image_paths = [os.path.join(self.image_folders[i], f) for f in image_files]
        item = self._preprocess(copy.deepcopy(sample["conversations"]), image_paths)

        merge = self.processor.image_processor.merge_size
        n_image_tokens = int(item["image_grid_thw"][0].prod()) // (merge * merge)
        if len(item["input_ids"]) + n_image_tokens > self.tokenizer.model_max_length:
            rank0_print(f"[dataset] skip sample {i}: longer than model_max_length")
            return None
        return item

    def _preprocess(self, conversations: List[Dict], image_sources: List,
                    system_message: Optional[str] = None) -> Dict:
        """``image_sources`` entries may be file paths or already-decoded PIL images."""
        tokenizer, processor = self.tokenizer, self.processor
        processor.tokenizer = tokenizer
        roles = {"human": "user", "gpt": "assistant", "system": "system"}

        system_message = system_message or GROUNDING_SYSTEM_MESSAGE
        if roles.get(conversations[0]["from"]) == "system":
            system_message = conversations[0]["value"]
            conversations = conversations[1 : self.data_args.max_conv_turns]
        system_text = tokenizer.apply_chat_template(
            [{"role": "system", "content": [{"type": "text", "text": system_message}]}],
            chat_template=CHAT_TEMPLATE,
            tokenize=False,
        )
        input_ids = tokenizer.encode(system_text, add_special_tokens=False)
        targets = [IGNORE_INDEX] * len(input_ids)

        pixel_values = image_grid_thw = None
        images, patch_labels = [], []
        image_index = 0
        for conv in conversations:
            role = roles.get(conv.get("role", conv.get("from")), conv.get("role", conv.get("from")))
            content = conv.get("content", conv.get("value"))
            n_images = content.count(DEFAULT_IMAGE_TOKEN)
            if n_images > 0:
                if role != "user":
                    raise ValueError("Images are only supported in user turns.")
                placeholders = []
                for _ in range(n_images):
                    placeholders.append({
                        "type": "image",
                        "image": image_sources[image_index],
                        "min_pixels": self.data_args.min_pixels,
                        "max_pixels": self.data_args.max_pixels,
                    })
                    image_index += 1
                message = {
                    "role": role,
                    "content": placeholders + [{"type": "text", "text": content.replace(DEFAULT_IMAGE_TOKEN, "")}],
                }
                image_inputs, _ = process_vision_info([message])
                images.extend(image_inputs)
                text = tokenizer.apply_chat_template([message], chat_template=CHAT_TEMPLATE, tokenize=False)
                inputs = processor(text=[text], images=image_inputs, return_tensors="np")
                encoded = inputs.input_ids[0].tolist()
                if pixel_values is None:
                    pixel_values, image_grid_thw = inputs["pixel_values"], inputs["image_grid_thw"]
                else:
                    pixel_values = np.concatenate([pixel_values, inputs["pixel_values"]], axis=0)
                    image_grid_thw = np.concatenate([image_grid_thw, inputs["image_grid_thw"]], axis=0)
            elif role in ("user", "system"):
                message = {"role": role, "content": [{"type": "text", "text": content}]}
                encoded = tokenizer.encode(
                    tokenizer.apply_chat_template([message], chat_template=CHAT_TEMPLATE, tokenize=False),
                    add_special_tokens=False,
                )
            else:  # assistant
                message = {
                    "role": role,
                    "content": [{"type": "text", "text": content}],
                    "recipient": conv.get("recipient", "os"),
                    "end_turn": conv.get("end_turn", True),
                }
                if message["recipient"] == "os":
                    if not images:
                        raise ValueError("Grounding turn without an image.")
                    text, points = replace_coordinates_with_placeholders(content)
                    message["content"][0]["text"] = text
                    bbox, polygon = conv.get("bbox_gt"), conv.get("polygon_gt")
                    for point in points:
                        if polygon is not None:
                            patch_labels.append(
                                patch_labels_from_polygon(
                                    processor.image_processor, image_grid_thw, polygon, images[-1].size
                                )
                            )
                        elif bbox is not None:
                            patch_labels.append(
                                patch_labels_from_bbox(processor.image_processor, image_grid_thw, bbox)
                            )
                        else:
                            patch_labels.append(patch_labels_from_point(processor.image_processor, images[-1], point))
                encoded = tokenizer.encode(
                    tokenizer.apply_chat_template([message], chat_template=ASSISTANT_TEMPLATE, tokenize=False),
                    add_special_tokens=False,
                )

            input_ids += encoded
            targets += [IGNORE_INDEX] * len(encoded) if role in ("user", "system") else encoded

        # The placeholder end token is forced at inference and not trained by NTP.
        targets = [IGNORE_INDEX if t == self.placeholder_end_token_id else t for t in targets]
        item = {
            "input_ids": np.asarray(input_ids, dtype=np.int64),
            "labels": np.asarray(targets, dtype=np.int64),
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
        }
        if patch_labels:
            item["patch_labels"] = np.stack(patch_labels)
        return item


def _pad(seqs: List[np.ndarray], value) -> np.ndarray:
    out = np.full((len(seqs), max(len(x) for x in seqs)), value, dtype=np.int64)
    for i, x in enumerate(seqs):
        out[i, : len(x)] = x
    return out


class DataCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, np.ndarray]:
        max_len = self.tokenizer.model_max_length
        input_ids = [x["input_ids"][:max_len] for x in instances]
        labels = [x["labels"][:max_len] for x in instances]
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        input_ids = _pad(input_ids, pad_id)
        labels = _pad(labels, IGNORE_INDEX)
        batch = {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": input_ids != pad_id,
            "pixel_values": np.concatenate([x["pixel_values"] for x in instances], axis=0),
            "image_grid_thw": np.concatenate([x["image_grid_thw"] for x in instances], axis=0),
        }
        if all("patch_labels" in x for x in instances):
            batch["patch_labels"] = [x["patch_labels"] for x in instances]
        if all("points" in x for x in instances):
            # Normalized target points per sample, for the Gaussian patch target.
            batch["points"] = [x["points"] for x in instances]
        return batch
