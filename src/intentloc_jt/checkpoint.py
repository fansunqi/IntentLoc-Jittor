"""Torch-free checkpoint I/O: HF-style config + sharded safetensors <-> Jittor.

Checkpoints are read and written in exactly the format of the PyTorch
implementation (``config.json`` + ``model-*.safetensors`` +
``model.safetensors.index.json``, bf16 tensors), so the same checkpoint
directory can be used by both implementations.
"""

import copy
import json
import os
import re
import shutil
import struct
from typing import Dict, Iterable, Iterator, Optional, Tuple

import numpy as np

# safetensors dtype tag -> (numpy storage dtype, is bf16)
_ST_DTYPES = {
    "F64": (np.float64, False),
    "F32": (np.float32, False),
    "F16": (np.float16, False),
    "BF16": (np.uint16, True),
    "I64": (np.int64, False),
    "I32": (np.int32, False),
    "I16": (np.int16, False),
    "I8": (np.int8, False),
    "U8": (np.uint8, False),
    "BOOL": (np.bool_, False),
}

TOKENIZER_FILES = [
    "added_tokens.json",
    "chat_template.json",
    "generation_config.json",
    "merges.txt",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
]


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

class Config:
    """Attribute-style view of a HF ``config.json`` (with ``vision_config``)."""

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            if k == "vision_config" and isinstance(v, dict):
                v = Config(**v)
            setattr(self, k, v)

    @classmethod
    def from_pretrained(cls, path: str) -> "Config":
        with open(os.path.join(path, "config.json")) as f:
            cfg = cls(**json.load(f))
        cfg._normalize()
        return cfg

    def _normalize(self) -> None:
        # Same normalization as transformers' Qwen2_5_VLConfig.
        rope = getattr(self, "rope_scaling", None)
        if rope is not None:
            if rope.get("type") == "mrope":
                rope["type"] = "default"
            if "type" in rope and "rope_type" not in rope:
                rope["rope_type"] = rope["type"]
        vc = getattr(self, "vision_config", None)
        if vc is not None:
            if getattr(vc, "in_channels", None) is None:
                vc.in_channels = getattr(vc, "in_chans", 3)
            if getattr(vc, "out_hidden_size", None) is None:
                vc.out_hidden_size = self.hidden_size
        if getattr(self, "initializer_range", None) is None:
            self.initializer_range = 0.02

    def to_dict(self) -> Dict:
        out = {}
        for k, v in self.__dict__.items():
            if k.startswith("_"):
                continue
            out[k] = v.to_dict() if isinstance(v, Config) else copy.deepcopy(v)
        return out

    def save_pretrained(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "config.json"), "w") as f:
            json.dump(self.to_dict(), f, indent=2, sort_keys=True)

    def __contains__(self, key):
        return hasattr(self, key)


# ---------------------------------------------------------------------------
# safetensors
# ---------------------------------------------------------------------------

def bf16_bits_to_float32(bits: np.ndarray) -> np.ndarray:
    bits = np.asarray(bits)
    flat = np.ascontiguousarray(bits.reshape(-1)).astype(np.uint32) << 16  # works for 0-dim tensors too
    return flat.view(np.float32).reshape(bits.shape)


def float32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> bf16 bit pattern (``uint16``)."""
    x = np.asarray(x, dtype=np.float32)
    b = np.ascontiguousarray(x.reshape(-1)).view(np.uint32).astype(np.uint64)
    r = (b + 0x7FFF + ((b >> 16) & 1)) >> 16
    return r.astype(np.uint16).reshape(x.shape)


def round_to_bf16(x: np.ndarray) -> np.ndarray:
    return bf16_bits_to_float32(float32_to_bf16_bits(x))


def _read_header(path: str) -> Tuple[Dict, int]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    return header, 8 + n


def iter_safetensors(path: str, keys: Optional[Iterable[str]] = None) -> Iterator[Tuple[str, np.ndarray, str]]:
    """Yield ``(name, array, dtype_tag)``; bf16 tensors are returned as float32 (exact)."""
    header, offset = _read_header(path)
    header.pop("__metadata__", None)
    wanted = set(keys) if keys is not None else None
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    for name, info in header.items():
        if wanted is not None and name not in wanted:
            continue
        np_dtype, is_bf16 = _ST_DTYPES[info["dtype"]]
        start, end = info["data_offsets"]
        raw = mm[offset + start: offset + end]
        arr = np.frombuffer(raw, dtype=np_dtype).reshape(info["shape"])
        if is_bf16:
            arr = bf16_bits_to_float32(arr)
        yield name, arr, info["dtype"]


def checkpoint_shards(path: str):
    index = os.path.join(path, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            weight_map = json.load(f)["weight_map"]
        return sorted(set(weight_map.values()))
    single = os.path.join(path, "model.safetensors")
    if os.path.exists(single):
        return ["model.safetensors"]
    raise FileNotFoundError(f"No safetensors checkpoint in {path}")


def iter_checkpoint(path: str) -> Iterator[Tuple[str, np.ndarray, str]]:
    for shard in checkpoint_shards(path):
        yield from iter_safetensors(os.path.join(path, shard))


def save_safetensors(tensors: Dict[str, Tuple[np.ndarray, str]], path: str, metadata=None) -> int:
    """``tensors``: name -> (array, dtype_tag). bf16 arrays are given as float32."""
    header, blobs, offset = {}, [], 0
    for name in sorted(tensors):
        arr, tag = tensors[name]
        if tag == "BF16":
            data = float32_to_bf16_bits(arr).tobytes()
        else:
            data = np.ascontiguousarray(arr, dtype=_ST_DTYPES[tag][0]).tobytes()
        header[name] = {"dtype": tag, "shape": list(arr.shape), "data_offsets": [offset, offset + len(data)]}
        blobs.append(data)
        offset += len(data)
    header["__metadata__"] = metadata or {"format": "pt"}
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)
    return offset


def save_sharded(tensors: Iterable[Tuple[str, np.ndarray, str]], path: str,
                 max_shard_bytes: int = 5 * 1024 ** 3) -> None:
    """Write ``model-0000k-of-0000n.safetensors`` shards + index (HF layout)."""
    os.makedirs(path, exist_ok=True)
    shards, current, size = [], {}, 0
    for name, arr, tag in tensors:
        nbytes = arr.size * (2 if tag == "BF16" else np.dtype(_ST_DTYPES[tag][0]).itemsize)
        if current and size + nbytes > max_shard_bytes:
            shards.append(current)
            current, size = {}, 0
        current[name] = (arr, tag)
        size += nbytes
    if current:
        shards.append(current)
    for old in os.listdir(path):
        if re.match(r"model-\d+-of-\d+\.safetensors$", old) or old == "model.safetensors":
            os.remove(os.path.join(path, old))
    weight_map, total = {}, 0
    for i, shard in enumerate(shards):
        fname = f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        total += save_safetensors(shard, os.path.join(path, fname))
        for name in shard:
            weight_map[name] = fname
    with open(os.path.join(path, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}, f, indent=2)


def copy_tokenizer_files(src: str, dst: str) -> None:
    os.makedirs(dst, exist_ok=True)
    for name in TOKENIZER_FILES:
        s = os.path.join(src, name)
        if os.path.exists(s) and os.path.abspath(s) != os.path.abspath(os.path.join(dst, name)):
            shutil.copy2(s, os.path.join(dst, name))


def rename_key(key: str, mapping: Dict[str, str]) -> str:
    """First-match regex renaming (same semantics as transformers' ``key_mapping``)."""
    for pattern, replacement in mapping.items():
        new_key, n = re.subn(pattern, replacement, key)
        if n:
            return new_key
    return key
