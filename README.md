# IntentLoc (Jittor port)

A [Jittor](https://github.com/Jittor/jittor) implementation of
[IntentLoc](../IntentLoc) — *Reframing GUI Grounding as Intent-Level Object Detection* — with
**no PyTorch anywhere** in the runtime: the Qwen2.5-VL backbone, the IntentLoc head, the data
pipeline, inference, evaluation and training are all Jittor / numpy.

The original repository is left untouched; it is only *imported* by the parity tools in `tools/parity/`
to produce reference outputs.

```python
from intentloc_jt.inference import load_model, locate

model, processor = load_model("path/to/IntentLoc-GUI-7B")   # the released HF checkpoint, unmodified
pred = locate(model, processor, "screenshot.png", "open the settings menu")
x, y = pred["points"][0]            # normalized click point, best candidate first
print(pred["crosshairs"])           # per-decoder-layer crosshairs (normalized x, y)
```

Checkpoints are read and written in the HF format (sharded `safetensors` + `config.json`), so the
released 7B checkpoint loads as-is and checkpoints trained here load back in the PyTorch repo.

## What is implemented

| Piece | Module | Notes |
|---|---|---|
| Qwen2.5-VL vision tower (window + full attention, 2D RoPE, patch merger) | `intentloc_jt/qwen2_5_vl.py` | parameter names identical to HF |
| Qwen2.5-VL language model (M-RoPE, GQA, RMSNorm, SwiGLU) | `intentloc_jt/qwen2_5_vl.py` | |
| IntentLoc head (dual visual fusion, visual memory encoder, Crosshair Attention decoder, DCAR) | `intentloc_jt/modeling_intentloc.py` | same formulas and parameter layout as `IntentLoc/src/intentloc/modeling_intentloc.py`, incl. pre-release checkpoint key remapping |
| Losses (patch KL, crosshair Smooth-L1, LM) | `intentloc_jt/modeling_intentloc.py` | |
| Memory-efficient exact attention (chunked, recompute in backward) | `intentloc_jt/ops.py` | Jittor has no FlashAttention on CUDA |
| Activation checkpointing | `intentloc_jt/qwen2_5_vl.py` | `--gradient_checkpointing True` |
| Data pipeline (GUI-Actor JSON → ids/labels/pixel values/patch labels) | `intentloc_jt/dataset.py` | numpy; bit-identical to the PyTorch pipeline |
| Training loop, per-module LRs, length-grouped sampling, ckpt/resume | `intentloc_jt/trainer.py` | replaces HF `Trainer` + DeepSpeed |
| AdamW with fp32 master weights, sharded over ranks | `intentloc_jt/optim.py` | see "Training" for why |
| Inference / ScreenSpot-Pro evaluation / demo | `intentloc_jt/inference.py`, `eval/`, `examples/` | same post-processing (`select_regions`) |

## Installation

The code was developed and tested with the environment below (Linux, NVIDIA H20 / sm_90, driver 535,
system CUDA 12.2, g++ 9.4). **No PyTorch is installed in this environment.**

| Package | Version |
|---|---|
| Python | 3.10 |
| Jittor | 1.3.11.0 |
| CUDA / cuDNN (downloaded by Jittor) | 12.2 / 8 |
| transformers | 4.51.3 (required) |
| numpy | 1.26.4 (`<2`, pinned by Jittor) |
| Pillow / safetensors / PyYAML / Jinja2 | 12.3.0 / 0.8.0 / 6.0.4 / 3.1.6 |
| Open MPI (optional, multi-GPU) | 5.0.11 |
| pytest (optional, tests) | 9.2.0 |

**1. Create the conda environment**

```bash
git clone <this repo> && cd IntentLoc-Jittor
conda create -n intentloc_jt python=3.10 --override-channels -c conda-forge openmpi -y
conda activate intentloc_jt
```

`openmpi` is only needed for multi-GPU training, but it must be installed **before** Jittor is first
imported, because Jittor decides whether to build its MPI backend by looking for `mpicc` on `PATH`.
`--override-channels -c conda-forge` avoids the `CondaToSNonInteractiveError` that newer conda
versions raise when the Anaconda default channels' terms of service have not been accepted.

**2. Install Jittor**

```bash
pip install jittor
```

Jittor is published as a source distribution, so pip compiles a small C++ extension at install time;
`g++` (≥ 5.4) must be available. The install pulls `numpy<2`, so create a dedicated environment
rather than reusing one that needs numpy 2.x.

**3. Give Jittor a CUDA / cuDNN toolchain**

```bash
python -c "import jittor"      # triggers the first compilation
```

Jittor compiles its own CUDA kernels and needs a *development* CUDA + cuDNN, not just the driver.
If the system install is missing or too old, the first import fails with
`CUDA found but cudnn is not loaded`; in that case let Jittor fetch a matching toolchain:

```bash
python -m jittor_utils.install_cuda     # downloads CUDA 12.2 + cuDNN 8 into ~/.cache/jittor/jtcuda
```

This is what the tested environment uses — the H20 (sm_90) works fine with Jittor's CUDA 12.2 bundle
even though the PyTorch implementation is built against CUDA 12.8.

**4. Install the remaining dependencies and this package**

```bash
pip install -r requirements.txt
pip install -e .                 # optional; otherwise prefix commands with PYTHONPATH=src
pip install pytest               # optional, only to run tests/  (or: pip install -e ".[dev]")
```

`requirements.txt` pins `transformers==4.51.3` to match the PyTorch implementation, but here
transformers is used **only** for the tokenizer, the chat template and the image processor — no
model code — so it never imports torch. There is no `qwen_vl_utils` dependency either: that package
imports torch and torchvision at module level, so its image loading / `smart_resize` logic (v0.0.14)
is reproduced in `intentloc_jt/vision_process.py`. DeepSpeed, flash-attn, liger-kernel, accelerate
and TensorBoard are not used at all.

**5. Check the installation**

```bash
python -c "import jittor as jt, transformers, intentloc_jt; jt.flags.use_cuda = 1; \
print(jt.__version__, jt.has_cuda, transformers.__version__, (jt.ones(3) * 2).sum().item())"
PYTHONPATH=src python -m pytest tests/ -q      # 20 tests; ~2.5 min on a fresh env (kernel
                                               # compilation), ~20 s once the cache is warm
```

`scripts/setup_env.sh` performs all of the above non-interactively; `ENV_NAME`, `PYTHON` and
`NO_MPI=1` (skip Open MPI, single-GPU only) override the defaults.

**Troubleshooting**

* *First run is slow.* Jittor compiles operators on demand and caches them under `~/.cache/jittor`
  (which grows to ~16 GB including the CUDA bundle). The first model build takes a few minutes, and
  previously unseen tensor shapes trigger a few extra seconds of compilation. Set `JITTOR_HOME` to
  move the cache off a slow or quota-limited home directory.
* *`pip install jittor` fails with `Read-only file system`.* Jittor builds its wheel through pip's
  cache directory; if `PIP_CACHE_DIR` (possibly exported in your shell profile) points somewhere
  unwritable, the build aborts with a misleading error. Run with e.g. `PIP_CACHE_DIR=/tmp/pipcache`.
* *Behind a proxy.* Steps 2-3 download from PyPI and from Jittor's CDN, and the first multi-GPU run
  additionally downloads NCCL from GitHub, so export `http_proxy` / `https_proxy` for those steps.
* *`mpirun` refuses to start as root.* Open MPI 5 requires an explicit `--allow-run-as-root`; the
  training scripts pass `${MPIRUN_ARGS}` to `mpirun`, so run them with
  `MPIRUN_ARGS=--allow-run-as-root bash scripts/train_stage1_warmup.sh`. See also "Known
  limitations" below — multi-GPU training was not successfully validated in this environment.

## Inference

Same API and same checkpoint as the PyTorch implementation:

```bash
python examples/inference_demo.py --model path/to/IntentLoc-GUI-7B --image screenshot.png \
    --instruction "open the settings menu"
```

`load_model(path, dtype="bfloat16")`; `dtype="float32"` runs everything in fp32 (useful for parity
checks). Inference keeps the bf16 weights and enables TF32 tensor cores, which is exact for bf16
operands (see `ops.matmul`).

### Evaluation (ScreenSpot-Pro)

```bash
bash scripts/eval_screenspot_pro.sh path/to/IntentLoc-GUI-7B path/to/ScreenSpot-Pro 0
```

Identical preprocessing (screenshots resized to 3200×1800, target = 3200·1800 pixels), identical
metrics (`hit_top1`, `overlap_top1`, `hit_topk`, `overlap_topk` per group), same `metrics.tsv`.

## Training

```bash
# stage 1: VLM frozen, head + new token embeddings
GUI_ACTOR_DATA=... BASE_MODEL=Qwen/Qwen2.5-VL-7B-Instruct bash scripts/train_stage1_warmup.sh
# stage 2: joint SFT with three learning rates
GUI_ACTOR_DATA=... INTENTLOC_EXTRA_DATA=... STAGE1_CKPT=... bash scripts/train_stage2_sft.sh
```

The scripts mirror the PyTorch recipes (global batch 64, same LRs / schedules / loss weights /
`--tune_backbone`, `--use_crosshair`, `--intentloc_num_layers`, ...) and launch with
`mpirun -np $NUM_GPUS python train.py` (add `--allow-run-as-root` to `mpirun` when running as root).

What replaces the PyTorch training stack:

| PyTorch | here |
|---|---|
| HF `Trainer` | `IntentLocTrainer`: epoch loop, gradient accumulation, global-norm clipping, logging, `save_steps` + automatic resume from the latest `checkpoint-*` |
| DeepSpeed ZeRO-3 | data-parallel MPI (gradients averaged with `mpi_all_reduce`) + AdamW with **fp32 master weights** and ZeRO-1-style sharded fp32 states (`--shard_optimizer True`). Full-parameter stage 2 of a 7B model therefore needs ~3-4 bytes/param of optimizer state per rank, not the ~1/8 of ZeRO-3 — see `optim.py`. |
| bf16 + TF32 | `--bf16 True` (weights bf16, all reductions/sums in fp32) |
| flash-attn / SDPA | `intentloc_jt.ops.attention`: exact softmax attention, fp32 logits, query-chunked so the `[H, L, S]` score matrix never exceeds a fixed memory budget, with recompute-in-backward for training |
| liger-kernel | not needed: the LM loss uses a chunked `logitsᵀ`-free path (a gather over the valid tokens only) |

Checkpoints are written as `checkpoint-<step>/` with `config.json`, sharded `safetensors`,
tokenizer + processor files, `optimizer.pkl.rank<r>` shards and `trainer_step.pkl`.

## Numerical fidelity

`tools/parity/` contains the harnesses used to validate the port against the original code
(the PyTorch side only *imports* the original repo, `PYTHONPATH=../IntentLoc/src`):

| Tool | What it checks |
|---|---|
| `torch_ref_head.py` / `check_head.py` | the IntentLoc head on its own: weights, forward outputs, losses, gradients of every parameter and of all inputs, fp32 and bf16, several ablation settings |
| `torch_ref_model.py` / `check_model.py` | a tiny Qwen2.5-VL + IntentLoc (tokenizer/processor from the released checkpoint): data pipeline, full model losses, eval patch distributions, gradients of all 164 parameters in fp32 and bf16, single-image `locate` |
| `predict_sspro.py` / `compare_sspro.py` / `compare_runs.py` | the released 7B model on ScreenSpot-Pro samples, per-sample |

Measured (H20, CUDA 12.2):

* **Data pipeline**: token ids, labels, attention masks, pixel values, image grids and patch labels
  are **bit-identical** to the PyTorch pipeline.
* **Head parity (fp32)**: patch distribution 1e-7 .. 1e-6 relative, all parameter gradients
  2.4e-6 norm-relative — the same level as PyTorch's own fp32-vs-fp64 error (9.9e-7).
* **Tiny full model (fp32)**: loss 9.7e-9, patch distributions 4.4e-7, gradients 2.4e-6; `locate`
  returns bit-comparable click points.
* **bf16**: patch distributions 7e-3 relative and gradients 1.1e-2 norm-relative *vs the fp64 oracle*,
  i.e. the same bf16 noise as PyTorch's own bf16 run (6e-3 / 1.1e-2) — the two frameworks differ by
  bf16 rounding order, not by a formula.
* **7B checkpoint** (the released IntentLoc-GUI-7B), 50 ScreenSpot-Pro screenshots, bf16:
  see the table below; against an fp32 oracle on the same screenshots, PyTorch-bf16 and
  Jittor-bf16 differ from fp32 by the same amount (patch-distribution total variation
  0.019 vs 0.020), and fp32-vs-fp32 agreement is TV ≤ 0.02 with identical click points on 7/8.

| run (50 samples, bf16) | hit@1 | differing samples | median time / sample |
|---|---|---|---|
| PyTorch, FlashAttention-2 | 54.0 % | 1 / 50 | 2.3 s |
| Jittor | 56.0 % | 1 / 50 | 5.8 s |

Per sample the two runs agree closely: patch-distribution total variation median 0.021, top-1 click
point identical (<1e-3) on 42/50 screenshots, crosshair coordinates within 0.005 (median).
(50 samples is ±7 % around the checkpoint's 58.7 % full-set number; per-sample bf16 noise moves
individual predictions, as the original README notes.)

## Jittor issues found and how they are handled

* **bf16 GEMM crash.** Jittor 1.3.11 dispatches bf16 `@` to `cublasGemmEx` with
  `CUBLAS_COMPUTE_16F`, which cuBLAS rejects for bf16 operands; for small row counts (e.g. 1×3584 @
  3584×3584) it segfaults/SIGFPEs. `ops.matmul` therefore upcasts low-precision operands to fp32 and
  uses a valid fp32/TF32 GEMM (bf16 values are exact in both), which equals a bf16 GEMM with fp32
  accumulation.
* **No FlashAttention / SDPA on CUDA.** `ops.attention` implements exact attention with fp32 logits,
  query chunking and a custom backward that recomputes the score matrix.
* **`Var.update()` copies the `stop_grad` flag** of the value it is assigned. Since the new weight is
  computed from stop-grad optimizer state, every parameter silently froze after the first optimizer
  step; `optim.py` calls `start_grad()` on trainable parameters after each update (regression-tested
  against a float64 reference AdamW).
* **`jt.optim.AdamW` keeps moments in the parameter dtype** (bf16 → the `1-β` updates vanish) and its
  `load_state_dict` silently drops the moments, so resume would lose the optimizer state.
  `intentloc_jt/optim.py` implements AdamW with fp32 master weights and a state dict that round-trips.
* **0-dim parameters** are stored by Jittor as shape `[1]`; `gate_logit` / `spatial_scale` are
  reshaped on load and save so the checkpoint stays byte-compatible with PyTorch.
* Element-wise ops and reductions run in the *input* dtype in Jittor, while PyTorch kernels compute
  in fp32 and round once, so `ops.py` upcasts every such op explicitly.

## Repository structure

```
src/intentloc_jt/
  modeling_intentloc.py   IntentLoc head + Qwen2.5-VL wrapper (training forward, single-pass locate)
  qwen2_5_vl.py           Qwen2.5-VL vision tower + language model in Jittor
  ops.py                  numerically faithful ops: fp32-accumulating matmul/softmax/norm, attention
  checkpoint.py           HF config + sharded safetensors I/O (torch-free)
  dataset.py              GUI-Actor-format dataset and collator (numpy)
  vision_process.py       qwen_vl_utils equivalent (image loading / smart_resize)
  trainer.py              training loop, per-module LRs, sampling, checkpoints
  optim.py                AdamW with fp32 master weights, rank-sharded state
  inference.py            prompt construction, patch distribution -> click points
  constants.py            special tokens, prompts, chat templates (copied from the original repo)
train.py                  training entry point (both stages)
eval/screenspot_pro.py    ScreenSpot-Pro evaluation
configs/                  data mixtures (same as the original repo)
scripts/                  env setup, training, evaluation launchers
tools/parity/             PyTorch-vs-Jittor comparison harnesses
tests/                    unit tests (attention op, head, checkpoint I/O, click post-processing)
```

## Tests

```bash
PYTHONPATH=src python -m pytest tests/          # 20 tests: attention op (fwd/bwd, chunking, masking,
                                                # dropout), IntentLoc head, checkpoint I/O, AdamW vs a
                                                # float64 reference, schedules, sampling, click regions
```

A training run on the tiny model (3 samples, 12 steps, stage-2 style losses) drives the LM loss from
11.90 to 10.46, and the resulting checkpoint loads in the PyTorch repo with no missing or unexpected
keys and reproduces the same predictions (patch-distribution TV 1e-7, identical click points).

## Known limitations

* **Multi-GPU training is implemented but not validated end-to-end here.** The trainer uses Jittor's
  MPI backend (data-parallel gradient averaging, sharded optimizer state, broadcast after each step),
  and `mpirun -np N python train.py` is the documented entry point; in this environment (running as
  root with conda-forge OpenMPI on 2x H20) a 2-rank job hung during startup, so only single-GPU
  training was exercised. Use `--gradient_accumulation_steps` to reach the recipe's global batch on
  one device. There is no ZeRO-3 parameter partitioning, so full fine-tuning of 7B needs
  (2 bytes/param weights + 12 bytes/param optimizer state, shared across ranks) of device memory.
  Stage 1 (head only) is cheap.
* Video inputs and `generate()` are not supported (the original model does not use them either:
  inference is a single forward pass with the placeholder token in the prompt).
* fp16 checkpoints are not read (the released model is bf16).

## Citation

Same as the original repository:

```bibtex
@misc{intentloc2026,
  title  = {Reframing GUI Grounding as Intent-Level Object Detection},
  author = {Anonymous},
  year   = {2026},
  note   = {Under review}
}
```

## Acknowledgements

This is a port of [IntentLoc](../IntentLoc), which builds on
[GUI-Actor](https://github.com/microsoft/GUI-Actor) and [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL).
```
