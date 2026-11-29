"""Inference utilities: prompt construction, patch distribution -> click point."""

from collections import deque
from typing import Dict, List, Optional, Tuple, Union

import jittor as jt
import numpy as np
from PIL import Image

from intentloc_jt import ops
from intentloc_jt.constants import ASSISTANT_PLACEHOLDER_PREFIX, CHAT_TEMPLATE, GROUNDING_SYSTEM_MESSAGE
from intentloc_jt.vision_process import process_vision_info


def build_conversation(image: Union[str, Image.Image], instruction: str,
                       system_message: str = GROUNDING_SYSTEM_MESSAGE) -> List[Dict]:
    return [
        {"role": "system", "content": [{"type": "text", "text": system_message}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": instruction},
            ],
        },
    ]


def _as_numpy(probs) -> Tuple[np.ndarray, np.ndarray]:
    """Return (values used for thresholding, fp32 scores). bf16 values are exactly representable in fp32."""
    if isinstance(probs, jt.Var):
        probs = ops.f32(probs).numpy()
    arr = np.asarray(probs, dtype=np.float32).reshape(-1)
    return arr, arr


def select_regions(
    patch_probs,
    n_width: int,
    n_height: int,
    activation_threshold: float = 0.3,
    dtype: Optional[str] = None,
) -> Tuple[List[Tuple[float, float]], List[float]]:
    """Turn a patch distribution into ranked candidate points (Appendix E).

    Patches with probability strictly greater than ``activation_threshold * max``
    are grouped into 4-connected components. Each component is scored by its mean
    probability and represented by its probability-weighted centroid.

    Returns normalized (x, y) centers and scores, sorted by score (descending).
    """
    if dtype is None and isinstance(patch_probs, jt.Var):
        dtype = ops.dtype_name(patch_probs.dtype)
    raw, scores = _as_numpy(patch_probs)
    # Compare in the distribution's own dtype, as PyTorch does: `raw > python_float`
    # rounds the scalar to the tensor dtype (bf16 for released models).
    thresh = float(raw.max()) * activation_threshold
    if dtype == "bfloat16":
        from intentloc_jt.checkpoint import round_to_bf16

        thresh = float(round_to_bf16(np.asarray([thresh], dtype=np.float32))[0])
    else:
        thresh = float(np.float32(thresh))
    active = np.nonzero(raw > thresh)[0].tolist()
    active_set = set(active)
    visited = set()
    centers, region_scores = [], []
    for start in active:  # ascending index order -> deterministic tie-breaking
        if start in visited:
            continue
        visited.add(start)
        region, queue = [start], deque([start])
        while queue:
            idx = queue.popleft()
            y, x = divmod(idx, n_width)
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < n_height and 0 <= nx < n_width:
                    nidx = ny * n_width + nx
                    if nidx in active_set and nidx not in visited:
                        visited.add(nidx)
                        region.append(nidx)
                        queue.append(nidx)
        values = [float(scores[i]) for i in region]
        total = sum(values)
        cx = sum(((i % n_width) + 0.5) / n_width * v for i, v in zip(region, values)) / total
        cy = sum(((i // n_width) + 0.5) / n_height * v for i, v in zip(region, values)) / total
        centers.append((cx, cy))
        region_scores.append(total / len(region))
    order = sorted(range(len(centers)), key=lambda i: region_scores[i], reverse=True)
    return [centers[i] for i in order], [region_scores[i] for i in order]


def prepare_inputs(processor, image: Union[str, Image.Image], instruction: str,
                   system_message: str = GROUNDING_SYSTEM_MESSAGE) -> Dict[str, np.ndarray]:
    conversation = build_conversation(image, instruction, system_message)
    text = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=False,
                                         chat_template=CHAT_TEMPLATE)
    text += ASSISTANT_PLACEHOLDER_PREFIX
    image_inputs, _ = process_vision_info(conversation)
    return dict(processor(text=[text], images=image_inputs, padding=True, return_tensors="np"))


def locate(
    model,
    processor,
    image: Union[str, Image.Image],
    instruction: str,
    topk: int = 3,
    activation_threshold: float = 0.3,
    system_message: str = GROUNDING_SYSTEM_MESSAGE,
    return_patch_probs: bool = False,
) -> Dict:
    """Predict the click location for ``instruction`` on ``image``.

    Returns a dict with ``points`` (top-k normalized (x, y), best first),
    ``scores``, ``crosshairs`` (per decoder layer, normalized (x, y)) and the
    patch grid size. Set ``return_patch_probs`` to also get the distribution.
    """
    inputs = prepare_inputs(processor, image, instruction, system_message)
    out = model.locate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        pixel_values=inputs["pixel_values"],
        image_grid_thw=inputs["image_grid_thw"],
    )
    probs = out["patch_probs"][0]  # single placeholder query
    points, scores = select_regions(probs, out["n_width"], out["n_height"], activation_threshold)
    pred = {
        "points": points[:topk],
        "scores": scores[:topk],
        "crosshairs": [ops.f32(c[0]).numpy().tolist() for c in out["crosshairs"]],
        "n_width": out["n_width"],
        "n_height": out["n_height"],
    }
    if return_patch_probs:
        pred["patch_probs"] = ops.f32(probs).numpy()
    return pred


def load_model(model_name_or_path: str, dtype: str = "bfloat16", use_cuda: bool = True, **kwargs):
    """Load an IntentLoc checkpoint and its processor (HF format, no PyTorch needed)."""
    from transformers import AutoProcessor

    from intentloc_jt.modeling_intentloc import IntentLocForConditionalGeneration

    jt.flags.use_cuda = int(use_cuda and jt.has_cuda)
    if dtype == "bfloat16":
        # bf16 operands are exact in TF32, so TF32 tensor cores give the same products (see ops.matmul).
        jt.flags.use_tensorcore = 1
    processor = AutoProcessor.from_pretrained(model_name_or_path)
    model = IntentLocForConditionalGeneration.from_pretrained(model_name_or_path, dtype=dtype)
    model.eval()
    return model, processor
