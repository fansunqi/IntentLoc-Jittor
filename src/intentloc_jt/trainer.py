"""Training loop for IntentLoc in Jittor (replaces the HF ``Trainer`` of the PyTorch code).

Reproduces what the PyTorch training actually does:

* per-module learning rates (backbone / IntentLoc head + token embeddings / crosshair MLPs),
* AdamW with ``weight_decay`` only on non-LayerNorm, non-bias parameters,
* linear or cosine schedule with warmup ratio, gradient clipping by global norm,
* length-grouped sampling (``group_by_modality_length``),
* gradient accumulation, data-parallel training over MPI (gradients averaged),
* checkpointing every ``save_steps`` with automatic resume, loss logging.
"""

import json
import math
import os
import random
import re
import shutil
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import jittor as jt
import numpy as np

from intentloc_jt import ops
from intentloc_jt.checkpoint import copy_tokenizer_files
from intentloc_jt.constants import END_OF_TURN_TOKEN
from intentloc_jt.optim import AdamW
from intentloc_jt.utils import get_rank, get_world_size, rank0_print

HEAD_PARAM_MARKERS = ("intentloc_head", "embed_tokens")
CROSSHAIR_PARAM_MARKERS = ("crosshair.",)


@dataclass
class TrainingArguments:
    output_dir: str = "checkpoints/intentloc"
    learning_rate: float = 5e-5
    learning_rate_head: Optional[float] = None
    learning_rate_crosshair: float = 5e-5
    weight_decay: float = 0.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    max_grad_norm: float = 1.0
    num_train_epochs: float = 1.0
    max_steps: int = -1
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 1
    lr_scheduler_type: str = "cosine"       # cosine | linear | constant
    warmup_ratio: float = 0.0
    warmup_steps: int = 0
    logging_steps: int = 10
    save_steps: int = 2000
    save_total_limit: Optional[int] = None
    seed: int = 42
    data_seed: Optional[int] = None
    group_by_modality_length: bool = True
    gradient_checkpointing: bool = False
    shard_optimizer: bool = True      # ZeRO-1-style sharding of fp32 master weights / moments
    bf16: bool = True
    model_max_length: int = 24576
    dataloader_num_workers: int = 0


def group_by_length_indices(lengths: List[int], batch_size: int, generator: random.Random) -> List[int]:
    """Length-grouped sampling (``transformers`` ``LengthGroupedSampler``): shuffle, then sort
    within mega-batches of ``50 x batch_size`` so that each batch has similar lengths."""
    indices = list(range(len(lengths)))
    generator.shuffle(indices)
    mega = batch_size * 50
    out = []
    for i in range(0, len(indices), mega):
        chunk = indices[i: i + mega]
        chunk.sort(key=lambda j: lengths[j], reverse=True)
        batches = [chunk[k: k + batch_size] for k in range(0, len(chunk), batch_size)]
        generator.shuffle(batches)
        for b in batches:
            out.extend(b)
    return out


def lr_lambda(step: int, total_steps: int, warmup: int, kind: str) -> float:
    if step < warmup:
        return step / max(1, warmup)
    progress = (step - warmup) / max(1, total_steps - warmup)
    progress = min(1.0, max(0.0, progress))
    if kind == "cosine":
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    if kind == "linear":
        return 1.0 - progress
    return 1.0


def is_no_decay(name: str) -> bool:
    """``get_parameter_names(model, ALL_LAYERNORM_LAYERS)`` + no decay on biases."""
    return name.endswith(".bias") or "norm" in name.split(".")[-2:][0].lower() or re.search(
        r"(^|\.)(norm|ln_q|input_layernorm|post_attention_layernorm|attn_norm|ffn_norm|final_norm)(\.|$)", name
    ) is not None


class IntentLocTrainer:
    """Minimal, explicit training loop (Jittor has no Trainer abstraction)."""

    def __init__(self, model, args: TrainingArguments, train_dataset, data_collator, tokenizer, processor=None):
        self.model, self.args, self.dataset = model, args, train_dataset
        self.collate, self.tokenizer, self.processor = data_collator, tokenizer, processor
        self.rank, self.world_size = get_rank(), get_world_size()
        self.global_batch = args.per_device_train_batch_size * args.gradient_accumulation_steps * self.world_size
        steps_per_epoch = max(1, len(train_dataset) // self.global_batch)
        self.total_steps = args.max_steps if args.max_steps > 0 else int(steps_per_epoch * args.num_train_epochs)
        self.warmup = args.warmup_steps or int(args.warmup_ratio * self.total_steps)
        self.optimizer, self.groups = self._create_optimizer()
        self.step = 0
        self._loss_sum, self._loss_terms, self._n_log = 0.0, {}, 0

    # -- optimizer -----------------------------------------------------------

    def _create_optimizer(self):
        args = self.args
        named = [(n, p) for n, p in self.model.named_parameters() if not p.is_stop_grad()]
        lr = {"backbone": args.learning_rate,
              "head": args.learning_rate_head if args.learning_rate_head is not None else args.learning_rate,
              "crosshair": args.learning_rate_crosshair if args.learning_rate_head is not None
              else args.learning_rate}
        buckets: Dict = {(g, d): [] for g in lr for d in (True, False)}
        for name, p in named:
            if any(m in name for m in CROSSHAIR_PARAM_MARKERS):
                group = "crosshair"
            elif any(m in name for m in HEAD_PARAM_MARKERS):
                group = "head"
            else:
                group = "backbone"
            buckets[(group, not is_no_decay(name))].append(p)
        param_groups = []
        for (group, decay), params in buckets.items():
            if params:
                param_groups.append({"params": params, "lr": lr[group],
                                     "weight_decay": args.weight_decay if decay else 0.0})
        for group in lr:
            n = sum(p.numel() for (g, _), ps in buckets.items() if g == group for p in ps)
            if n:
                rank0_print(f"[optimizer] {group}: lr={lr[group]}, {n / 1e6:.1f}M params")
        opt = AdamW(param_groups, lr=args.learning_rate, eps=args.adam_epsilon,
                    betas=(args.adam_beta1, args.adam_beta2), weight_decay=args.weight_decay,
                    shard=args.shard_optimizer)
        if opt.shard:
            rank0_print(f"[optimizer] fp32 master weights + moments sharded over {self.world_size} ranks")
        return opt, param_groups

    def _set_lr(self):
        scale = lr_lambda(self.step, self.total_steps, self.warmup, self.args.lr_scheduler_type)
        for group, spec in zip(self.optimizer.param_groups, self.groups):
            group["lr"] = spec["lr"] * scale

    # -- checkpointing -------------------------------------------------------

    def _checkpoint_dir(self, step: int) -> str:
        return os.path.join(self.args.output_dir, f"checkpoint-{step}")

    def save_checkpoint(self, step: int) -> None:
        path = self._checkpoint_dir(step)
        os.makedirs(path, exist_ok=True)
        if self.rank != 0:                      # non-zero ranks only write their optimizer shard
            self.optimizer.save(os.path.join(path, "optimizer.pkl"))
            return
        # Save with <|diff_marker|> as EOS, matching the chat format (as the PyTorch trainer does).
        eos = self.tokenizer.convert_tokens_to_ids(END_OF_TURN_TOKEN)
        old_eos = getattr(self.model.config, "eos_token_id", None)
        self.model.config.eos_token_id = [eos]
        try:
            self.model.save_pretrained(path)
        finally:
            self.model.config.eos_token_id = old_eos
        self.tokenizer.save_pretrained(path)
        if self.processor is not None:
            self.processor.save_pretrained(path)   # image processor settings (preprocessor_config.json)
        self.optimizer.save(os.path.join(path, "optimizer.pkl"))
        jt.save({"step": step}, os.path.join(path, "trainer_step.pkl"))
        with open(os.path.join(path, "trainer_state.json"), "w") as f:
            json.dump({"global_step": step, "total_steps": self.total_steps, "args": asdict(self.args)}, f, indent=2)
        rank0_print(f"[save] {path}")
        if self.args.save_total_limit:
            ckpts = sorted(self._existing_checkpoints(), key=lambda s: s)
            for old in ckpts[: max(0, len(ckpts) - self.args.save_total_limit)]:
                shutil.rmtree(self._checkpoint_dir(old), ignore_errors=True)

    def _existing_checkpoints(self) -> List[int]:
        if not os.path.isdir(self.args.output_dir):
            return []
        steps = []
        for name in os.listdir(self.args.output_dir):
            m = re.fullmatch(r"checkpoint-(\d+)", name)
            if m and os.path.exists(os.path.join(self.args.output_dir, name, "trainer_step.pkl")):
                steps.append(int(m.group(1)))
        return sorted(steps)

    def maybe_resume(self) -> int:
        """Resume weights / optimizer state / step from the latest checkpoint in ``output_dir``."""
        steps = self._existing_checkpoints()
        if not steps:
            return 0
        path = self._checkpoint_dir(steps[-1])
        rank0_print(f"[resume] loading {path}")
        from intentloc_jt.checkpoint import iter_checkpoint

        params = dict(self.model.named_parameters())
        for name, arr, _ in iter_checkpoint(path):
            if name in params:
                params[name].update(jt.array(arr.reshape(params[name].shape)).cast(params[name].dtype))
        if not self.optimizer.load(os.path.join(path, "optimizer.pkl")):
            rank0_print("[resume] WARNING: no optimizer state found; moments start from zero")
        self.step = int(jt.load(os.path.join(path, "trainer_step.pkl"))["step"])
        jt.sync_all()
        return self.step

    # -- training ------------------------------------------------------------

    def _index_stream(self):
        """Yield batches of dataset indices for this rank, epoch after epoch."""
        gen = random.Random((self.args.data_seed if self.args.data_seed is not None else self.args.seed))
        micro = self.args.per_device_train_batch_size
        epoch = 0
        while True:
            if self.args.group_by_modality_length:
                order = group_by_length_indices(self.dataset.modality_lengths, self.global_batch, gen)
            else:
                order = list(range(len(self.dataset)))
                gen.shuffle(order)
            n_micro = len(order) // (micro * self.world_size)
            for i in range(n_micro):
                start = (i * self.world_size + self.rank) * micro
                yield order[start: start + micro]
            epoch += 1

    def train(self) -> None:
        args = self.args
        os.makedirs(args.output_dir, exist_ok=True)
        start_step = self.maybe_resume()
        stream = self._index_stream()
        for _ in range(start_step * args.gradient_accumulation_steps):  # fast-forward the sampler
            next(stream)
        rank0_print(f"[train] {self.total_steps} steps, global batch {self.global_batch}, "
                    f"starting at step {self.step}")
        self.model.train()
        t0 = time.time()
        while self.step < self.total_steps:
            self._set_lr()
            self.optimizer.zero_grad()
            terms = {}
            for _ in range(args.gradient_accumulation_steps):
                batch = self.collate([self.dataset[i] for i in next(stream)])
                out = self.model(**batch)
                loss = out.loss / args.gradient_accumulation_steps
                self.optimizer.backward(loss)
                for k, v in (self.model._last_losses or {}).items():
                    if v is not None:
                        terms[k] = terms.get(k, 0.0) + float(v.item()) / args.gradient_accumulation_steps
                self._loss_sum += float(out.loss.item()) / args.gradient_accumulation_steps
            self.optimizer.clip_grad_norm(args.max_grad_norm)
            self.optimizer.step()
            self.step += 1
            self._n_log += 1
            for k, v in terms.items():
                self._loss_terms[k] = self._loss_terms.get(k, 0.0) + v
            if self.step % args.logging_steps == 0:
                lr_now = self.optimizer.param_groups[0]["lr"]
                breakdown = " ".join(f"{k}={v / self._n_log:.4f}" for k, v in sorted(self._loss_terms.items()))
                rank0_print(f"[step {self.step}/{self.total_steps}] loss={self._loss_sum / self._n_log:.4f} "
                            f"{breakdown} lr={lr_now:.3g} {(time.time() - t0) / self._n_log:.2f}s/step")
                self._loss_sum, self._loss_terms, self._n_log, t0 = 0.0, {}, 0, time.time()
            if args.save_steps and self.step % args.save_steps == 0:
                self.save_checkpoint(self.step)
        self.save_final()

    def save_final(self) -> None:
        if self.rank != 0:
            return
        eos = self.tokenizer.convert_tokens_to_ids(END_OF_TURN_TOKEN)
        old_eos = getattr(self.model.config, "eos_token_id", None)
        self.model.config.eos_token_id = [eos]
        try:
            self.model.save_pretrained(self.args.output_dir)
        finally:
            self.model.config.eos_token_id = old_eos
        self.tokenizer.save_pretrained(self.args.output_dir)
        if self.processor is not None:
            self.processor.save_pretrained(self.args.output_dir)
        rank0_print(f"Model saved to {self.args.output_dir}")
