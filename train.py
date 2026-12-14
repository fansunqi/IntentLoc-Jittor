"""Train IntentLoc-GUI with Jittor (stage 1 warm start or stage 2 joint SFT).

Stage 1: freeze the VLM, train the IntentLoc head (+ new token embeddings).
Stage 2: train everything with separate learning rates for backbone / head / crosshairs.
See scripts/train_stage{1,2}_*.sh for the exact recipes.
"""

import argparse
import dataclasses
import os
import types

import jittor as jt
import numpy as np
from PIL import ImageFile
from transformers import AutoProcessor, AutoTokenizer

from intentloc_jt import ops
from intentloc_jt.checkpoint import Config
from intentloc_jt.constants import (
    ADDITIONAL_SPECIAL_TOKENS,
    PLACEHOLDER_END_TOKEN,
    PLACEHOLDER_START_TOKEN,
    PLACEHOLDER_TOKEN,
)
from intentloc_jt.dataset import DataCollator, GroundingDataset
from intentloc_jt.embodied_dataset import EmbodiedREGDataset
from intentloc_jt.modeling_intentloc import IntentLocForConditionalGeneration
from intentloc_jt.trainer import IntentLocTrainer, TrainingArguments
from intentloc_jt.utils import rank0_print

ImageFile.LOAD_TRUNCATED_IMAGES = True


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # model
    p.add_argument("--model_name_or_path", required=True,
                   help="Qwen2.5-VL-Instruct (stage 1) or an IntentLoc checkpoint (stage 2).")
    p.add_argument("--intentloc_num_layers", type=int, default=None, help="Encoder and decoder depth L.")
    p.add_argument("--intentloc_num_heads", type=int, default=None, help="Attention heads K.")
    p.add_argument("--use_dual_visual_fusion", type=str2bool, default=None)
    p.add_argument("--use_crosshair", type=str2bool, default=None, help="False = vanilla cross-attention.")
    p.add_argument("--target_distribution", default=None,
                   help="uniform (Eq. 6, GUI) or gaussian (IntentLoc-Embodied).")
    p.add_argument("--gaussian_sigma", type=float, default=None,
                   help="Gaussian target width, in patches.")
    # data
    p.add_argument("--data_path", required=True, help="YAML data mixture (see configs/data) or a single JSON file.")
    p.add_argument("--task", default="gui",
                   help="gui: GUI-Actor-format JSON. reg: Embodied-R1 parquet (natural images).")
    p.add_argument("--min_pixels", type=int, default=3136)
    p.add_argument("--max_pixels", type=int, default=5720064)
    p.add_argument("--max_conv_turns", type=int, default=10)
    # losses / trainable parameters
    p.add_argument("--tune_backbone", type=str2bool, default=False,
                   help="False: stage 1 (only head + new token embeddings). True: stage 2 (all parameters).")
    p.add_argument("--lm_loss_weight", type=float, default=0.0, help="<= 0 disables the LM loss on the action text.")
    p.add_argument("--patch_loss_weight", type=float, default=1.0)
    p.add_argument("--crosshair_loss_weight", type=float, default=0.1)
    # training
    for f in dataclasses.fields(TrainingArguments):
        kind = {bool: str2bool, int: int, float: float, str: str}.get(f.type, None)
        if f.name in ("learning_rate_head", "save_total_limit", "data_seed"):
            kind = float if f.name == "learning_rate_head" else int
        p.add_argument(f"--{f.name}", type=kind or str, default=f.default)
    return p.parse_args()


def str2bool(v):
    if isinstance(v, bool):
        return v
    return str(v).lower() in ("1", "true", "yes", "y")


def add_special_tokens(tokenizer, model) -> None:
    """Add the placeholder tokens; new embeddings are initialized to the mean embedding."""
    n_new = tokenizer.add_special_tokens({"additional_special_tokens": ADDITIONAL_SPECIAL_TOKENS})
    model.resize_token_embeddings(len(tokenizer))
    model.config.vocab_size = len(tokenizer)
    model.config.placeholder_token_id = tokenizer.convert_tokens_to_ids(PLACEHOLDER_TOKEN)
    model.config.placeholder_start_token_id = tokenizer.convert_tokens_to_ids(PLACEHOLDER_START_TOKEN)
    model.config.placeholder_end_token_id = tokenizer.convert_tokens_to_ids(PLACEHOLDER_END_TOKEN)
    return n_new


def configure_trainable_parameters(model, tune_backbone: bool) -> None:
    """Stage 1 trains the head and only the *rows* of the newly added token embeddings."""
    if tune_backbone:
        for p in model.parameters():
            p.start_grad()
        return
    for p in model.parameters():
        p.stop_grad()
    for p in model.intentloc_head.parameters():
        p.start_grad()
    embedding = model.model.embed_tokens.weight
    embedding.start_grad()
    n_new = len(ADDITIONAL_SPECIAL_TOKENS)

    def keep_new_rows(grad):
        keep = np.zeros((grad.shape[0], 1), dtype=np.float32)
        keep[-n_new:] = 1.0
        return grad * ops.to_dtype(jt.array(keep), grad.dtype)

    jt.register_hook(embedding, keep_new_rows)


def main():
    args = parse_args()
    jt.flags.use_cuda = 1
    jt.set_global_seed(args.seed)
    dtype = "bfloat16" if args.bf16 else "float32"
    if dtype == "bfloat16":
        jt.flags.use_tensorcore = 1  # exact for bf16 operands, see ops.matmul

    config = Config.from_pretrained(args.model_name_or_path)
    for name in ("intentloc_num_layers", "intentloc_num_heads", "use_dual_visual_fusion",
                 "use_crosshair", "target_distribution", "gaussian_sigma"):
        value = getattr(args, name)
        if value is not None:
            setattr(config, name, value)
    config.crosshair_loss_weight = args.crosshair_loss_weight
    model = IntentLocForConditionalGeneration.from_pretrained(args.model_name_or_path, config=config, dtype=dtype)
    model.config.use_cache = False
    model.set_loss_weights(lm=args.lm_loss_weight, patch=args.patch_loss_weight,
                           crosshair=args.crosshair_loss_weight)

    # Resize the vocabulary first: it replaces the embedding parameters, so
    # gradient hooks / requires_grad must be configured afterwards.
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, model_max_length=args.model_max_length,
                                              padding_side="right")
    add_special_tokens(tokenizer, model)

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    configure_trainable_parameters(model, args.tune_backbone)
    model.train()

    processor = AutoProcessor.from_pretrained(args.model_name_or_path, min_pixels=args.min_pixels,
                                              max_pixels=args.max_pixels)
    processor.tokenizer = tokenizer
    data_args = types.SimpleNamespace(min_pixels=args.min_pixels, max_pixels=args.max_pixels,
                                      max_conv_turns=args.max_conv_turns)
    dataset_cls = EmbodiedREGDataset if args.task == "reg" else GroundingDataset
    train_dataset = dataset_cls(args.data_path, tokenizer, processor, data_args)

    targs = TrainingArguments(**{f.name: getattr(args, f.name) for f in dataclasses.fields(TrainingArguments)})
    trainer = IntentLocTrainer(model=model, args=targs, train_dataset=train_dataset,
                               data_collator=DataCollator(tokenizer), tokenizer=tokenizer, processor=processor)
    trainer.train()
    model.config.use_cache = True
    rank0_print("done")


if __name__ == "__main__":
    main()
