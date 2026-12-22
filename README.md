<div align="center">

# IntentLoc

**Reframing GUI Grounding as Intent-Level Object Detection**

Jittor implementation of *IntentLoc: Reframing GUI Grounding as Intent-Level Object Detection*.

[![Hugging Face Daily Papers](https://img.shields.io/badge/🤗%20Daily%20Papers-2612.32063-yellow)](https://huggingface.co/papers/2612.32063)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB.svg)](https://www.python.org)
[![Jittor 1.3.11](https://img.shields.io/badge/Jittor-1.3.11-1E9BD7.svg)](https://github.com/Jittor/jittor)
[![Paper](https://img.shields.io/badge/Paper-PDF-B31B1B.svg)](assets/IntentLoc_paper.pdf)
[![arXiv](https://img.shields.io/badge/arXiv-2612.32063-B31B1B.svg)](https://arxiv.org/abs/2612.32063)
[![Project Page](https://img.shields.io/badge/Project-Page-4B9CD3.svg)](https://intentloc.vercel.app/)
[![Model](https://img.shields.io/badge/🤗%20Model-IntentLoc--GUI--7B-blue)](https://huggingface.co/fansunqi/IntentLoc-GUI-7B)
[![Model](https://img.shields.io/badge/🤗%20Model-IntentLoc--Embodied--3B-blue)](https://huggingface.co/fansunqi/IntentLoc-Embodied-3B)
[![Benchmark](https://img.shields.io/badge/🤗%20Dataset-Atypical--GUI--Bench-yellow)](https://huggingface.co/datasets/fansunqi/Atypical-GUI-Bench)
[![Data](https://img.shields.io/badge/🤗%20Dataset-IntentLoc--Grounding--Data-yellow)](https://huggingface.co/datasets/fansunqi/IntentLoc-Grounding-Data)

[Paper](assets/IntentLoc_paper.pdf) · [arXiv](https://arxiv.org/abs/2612.32063) · [HF Daily Papers](https://huggingface.co/papers/2612.32063) · [Project page](https://intentloc.vercel.app/)

</div>

This repository is the same model, training recipe and evaluation as the official PyTorch
implementation, re-implemented on [Jittor](https://github.com/Jittor/jittor) — **the only difference is
the deep-learning framework**. The method, the architecture, the losses, the hyper-parameters, the
data format and the released checkpoint are identical; the Jittor implementation runs without PyTorch
anywhere (the Qwen2.5-VL backbone, the IntentLoc head, the data pipeline, inference, evaluation and
training are Jittor / numpy). Checkpoints stay in the Hugging Face format, so the released 7B weights
load as-is and checkpoints trained here load back in the PyTorch repo.

The original implementation is left untouched; it is only *imported* by the parity tools in
`tools/parity/` to produce reference outputs.

<p align="center">
  <img src="assets/teaser.png" width="100%">
</p>

<p align="center">
  <i><b>Figure 1.</b> <b>(a)</b> LLM-based coordinate prediction suffers from error-prone
  position-to-coordinate mapping, while <b>(b)</b> detection models provide strong spatial modeling but
  lack high-level intent understanding. <b>(c)</b> IntentLoc bridges the two paradigms by letting a
  semantic query interact with visual features, enabling precise and robust grounding.</i>
</p>

## Abstract

VLM-based GUI agents formulate grounding as coordinate prediction, forcing the model to learn a
mapping from spatial locations to discrete coordinate tokens without explicit spatial supervision. We
revisit GUI grounding from a spatial detection perspective and find that existing object detectors
propose GUI-element-like regions but rarely rank the intended one first — they lack high-level intent
understanding. We therefore propose **IntentLoc**, an intent-level object detection model that uses
high-level semantic queries to equip a detector with intent understanding, and introduces **Crosshair
Attention** to progressively locate small GUI targets. Under the same backbone and training data,
IntentLoc-GUI outperforms pure coordinate prediction baselines by **10.6 points**, averaged with equal
weight over four GUI grounding benchmarks and two model sizes. We further introduce
**Atypical-GUI-Bench**, a manually curated benchmark for evaluating the robustness and generalization
of GUI grounding models under atypical in-the-wild visual observations. Additionally, when integrated
into an agentic framework with a VLM planner, our approach improves success on end-to-end GUI tasks.

## Resources

| Resource | Link |
|---|---|
| Paper | [assets/IntentLoc_paper.pdf](assets/IntentLoc_paper.pdf) |
| arXiv | [arXiv:2612.32063](https://arxiv.org/abs/2612.32063) |
| HuggingFace Papers | [2612.32063](https://huggingface.co/papers/2612.32063) |
| Project page | [intentloc.vercel.app](https://intentloc.vercel.app/) |
| **Model:** IntentLoc-GUI-7B | [🤗 fansunqi/IntentLoc-GUI-7B](https://huggingface.co/fansunqi/IntentLoc-GUI-7B) |
| **Model:** IntentLoc-Embodied-3B | [🤗 fansunqi/IntentLoc-Embodied-3B](https://huggingface.co/fansunqi/IntentLoc-Embodied-3B) |
| **Benchmark:** Atypical-GUI-Bench (1,000 samples) | [🤗 fansunqi/Atypical-GUI-Bench](https://huggingface.co/datasets/fansunqi/Atypical-GUI-Bench) |
| **Training data:** IntentLoc-Grounding-Data (78,853 samples) | [🤗 fansunqi/IntentLoc-Grounding-Data](https://huggingface.co/datasets/fansunqi/IntentLoc-Grounding-Data) |
| GUI-Actor-Data (public grounding corpus, used as well) | [🤗 cckeivnn/GUI-Actor-Data](https://huggingface.co/datasets/cckevinn/GUI-Actor-Data) |
| **Benchmark:** RoboRefIt 2K test split (pointing) | [🤗 IffYuan/Roborefit](https://huggingface.co/datasets/IffYuan/Roborefit) |
| **Training data:** RoboRefIt 35K (pointing) | [🤗 IffYuan/Embodied-R1-Dataset](https://huggingface.co/datasets/IffYuan/Embodied-R1-Dataset) |

## Method

<p align="center">
  <img src="assets/architecture.png" width="88%">
</p>

<p align="center">
  <i><b>Figure 2. Overview of the IntentLoc architecture.</b> <b>Top left:</b> the semantic query and
  visual features are extracted from the VLM backbone. <b>Bottom left:</b> the encoder aggregates the
  visual features into a visual memory. <b>Right:</b> the decoder introduces layer-wise crosshairs that
  guide cross-attention, and the final attention logits are read out directly as a patch
  distribution.</i>
</p>

Given a screenshot and an instruction, the VLM encodes the instruction into an intent-level
**semantic query** (the hidden state of a placeholder token) and produces both raw and contextualized
visual tokens, which are fused and aggregated into a visual memory by a Transformer encoder. An
L-layer Crosshair Attention decoder then predicts, at every layer, a 2D **crosshair** that biases
cross-attention towards the hypothesized region, so the query refines its location coarse-to-fine.
Every crosshair is directly supervised with the center of the target patch distribution, and the
final layer's cross-attention logits are combined across heads by **Direct Cross-Attention Readout**
(DCAR) to produce the output patch distribution. At inference, patches above `0.3 × max` are grouped
into connected components and the highest-scoring component's weighted centroid is returned as the
click point.

## Method in code

| Paper (Section 4) | Code (`src/intentloc_jt/modeling_intentloc.py`) |
|---|---|
| Semantic query *q*<sup>(0)</sup>: VLM hidden state of the placeholder token | `IntentLocForConditionalGeneration._gather_head_inputs` |
| Dual visual feature fusion, Eq. (1), gate ρ | `DualVisualFusion` (`fusion_gate.gate_logit`, ρ = σ(·)) |
| Visual memory encoder | `VisualMemoryEncoder` |
| Crosshair *r*<sup>(l)</sup> = σ(*f*<sub>l</sub>(LN(*q*))), Eq. (2) | `Crosshair.execute` (`decoder.layers[l].crosshair`) |
| Crosshair-centered Gaussian prior, Eq. (3), scale *s*<sub>l</sub> | `Crosshair.spatial_prior` (*s*<sub>l</sub> = softplus(`spatial_scale`) + 0.3) |
| Crosshair Attention decoder, Eq. (4)–(5) | `DecoderLayer`, `CrosshairAttentionDecoder` |
| Ground-truth patch distribution, Eq. (6) | `target_patch_distribution` |
| Layer-wise crosshair loss, Eq. (7) | `crosshair_loss` |
| Direct Cross-Attention Readout (DCAR), Eq. (8), head mixing ω | `DirectCrossAttentionReadout` (`readout.head_mixing_logits`) |
| Patch loss KL(*y* ‖ *ŷ*), Eq. (9) | `patch_kl_loss` |
| Gaussian patch target (IntentLoc-Embodied, replaces Eq. (6)) | `gaussian_patch_distribution` |
| Inference: threshold 0.3·max, 4-connected components, weighted centroid | `intentloc_jt.inference.select_regions` |

## Released checkpoint

| Model | Backbone | Benchmark | Weights |
|---|---|---|---|
| IntentLoc-GUI-7B | Qwen2.5-VL-7B-Instruct | ScreenSpot-Pro 58.7 | [🤗 fansunqi/IntentLoc-GUI-7B](https://huggingface.co/fansunqi/IntentLoc-GUI-7B) |
| IntentLoc-Embodied-3B | Qwen2.5-VL-3B-Instruct | RoboRefIt 88.4 | [🤗 fansunqi/IntentLoc-Embodied-3B](https://huggingface.co/fansunqi/IntentLoc-Embodied-3B) |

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
imports torch and torchvision at module level, so its image loading / `smart_resize` logic (v0.0.11,
the version pinned by the PyTorch implementation) is reproduced in `intentloc_jt/vision_process.py`.
DeepSpeed, flash-attn, liger-kernel, accelerate and TensorBoard are not used at all.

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

The API is the same as the PyTorch implementation:

```python
from intentloc_jt.inference import load_model, locate

model, processor = load_model("path/to/IntentLoc-GUI-7B")
pred = locate(model, processor, "screenshot.png", "open the settings menu")
x, y = pred["points"][0]          # normalized click point, best candidate first
print(pred["crosshairs"])         # per-decoder-layer crosshairs (normalized x, y)
```

or run `python examples/inference_demo.py --model <ckpt> --image <png> --instruction "<text>"`,
which also saves a visualization of the prediction and the crosshairs.

Inference needs a single forward pass of the VLM: the placeholder token is appended to the prompt,
its last-layer hidden state becomes the semantic query, and the IntentLoc head turns it into a patch
distribution. (Use `locate`; HF `generate()` is not supported by this model class.)

`load_model(path, dtype="bfloat16")` matches the PyTorch implementation, whose `load_model`
hardcodes `torch_dtype=torch.bfloat16` (and whose released checkpoint is stored in bf16), so bf16 is
the only dtype the original code ever runs. Inference keeps the bf16 weights and enables TF32 tensor
cores, which is exact for bf16 operands (see `ops.matmul`). A `dtype="float32"` option also exists;
see [Speed](#speed-fp32-jittor-vs-pytorch) below.

### Pre-release checkpoints

Checkpoints produced by the pre-release (GUI-Actor-based) code store the head as
`multi_patch_pointer_head.*`. `IntentLocForConditionalGeneration.from_pretrained` remaps them
automatically (`LEGACY_KEY_MAPPING` in `modeling_intentloc.py`), exactly like the PyTorch
implementation, so the loader accepts both key layouts and produces the same predictions.

## Evaluation (ScreenSpot-Pro)

Download [ScreenSpot-Pro](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro) (it should contain
`images/` and `annotations/all.json`) and run

```bash
bash scripts/eval_screenspot_pro.sh path/to/IntentLoc-GUI-7B path/to/ScreenSpot-Pro 0
```

Following GUI-Actor, screenshots are first resized to 3200×1800 pixels of area (aspect ratio
preserved). A prediction is correct when the top-1 point falls inside the ground-truth box (`hit_top1`).
Per-group results are written to `results/screenspot_pro/<ckpt>/metrics.tsv`. Preprocessing, metrics
and the output format are identical to the PyTorch implementation.

| | Dev | Creative | CAD | Scientific | Office | OS | Text | Icon | **Avg** |
|---|---|---|---|---|---|---|---|---|---|
| IntentLoc-GUI-7B (released) | 54.2 | 51.9 | 58.2 | 65.4 | 71.7 | 54.1 | 74.9 | 32.5 | **58.7** |

(hit@1; the table is the number reported for the released checkpoint in the PyTorch repo, measured on
1× H20, bf16, FlashAttention-2. This port reproduces it within bf16 noise — see "Numerical fidelity".)

## Speed: fp32, Jittor vs PyTorch

**In fp32, Jittor is substantially faster than PyTorch: 9.3 s vs 24.1 s per ScreenSpot-Pro screenshot
(2.6x), on the released 7B checkpoint, batch 1, 1× H20, median over 8 screenshots.**

The reason is the attention kernel. PyTorch's `load_model` hardcodes `torch_dtype=torch.bfloat16`, and
its bf16 path uses **FlashAttention-2**; FlashAttention-2 does not support fp32, so forcing an fp32
run (`from_pretrained(..., torch_dtype=torch.float32)`) makes attention fall back to the SDPA *math*
kernel — the naive `softmax(QKᵀ)V` with a materialized `[heads, seq, seq]` score matrix — which is
slow at these sequence lengths (7k-11k visual tokens). Jittor has no FlashAttention on CUDA, so
`ops.attention` is a custom exact attention: fp32 logits and softmax, cuBLAS GEMMs in the input
precision (TF32 tensor cores are optionally enabled; the numbers below are plain fp32), query-chunked
to bound memory. In fp32 it is therefore the faster of the two; in bf16 PyTorch's FlashAttention-2 is
about 2.5x faster than the chunked kernel, which is the gap the second row shows.

| precision | Jittor | PyTorch | notes |
|---|---|---|---|
| fp32 | **9.3 s** | 24.1 s | PyTorch falls back to the SDPA math kernel (no FlashAttention for fp32) |
| bf16 | 5.8 s | 2.3 s | PyTorch uses FlashAttention-2; Jittor uses the chunked exact kernel |

Same 8 screenshots, same checkpoint, same machine (bf16: median over the 50-sample run below). Both
implementations produce the same predictions in fp32 (patch-distribution total variation 0.005,
identical click point on 7/8 samples, identical hit@1) — the timing difference is pure kernel choice,
not a difference in what is computed.

## Numerical fidelity

The port is validated against the PyTorch implementation with the harnesses in `tools/parity/` (the
PyTorch side only *imports* the original repo, `PYTHONPATH=../IntentLoc/src`):

| Tool | What it checks |
|---|---|
| `torch_ref_head.py` / `check_head.py` | the IntentLoc head on its own: weights, forward outputs, losses, gradients of every parameter and of all inputs, fp32 and bf16, several ablation settings |
| `torch_ref_model.py` / `check_model.py` | a tiny Qwen2.5-VL + IntentLoc (tokenizer/processor from the released checkpoint): data pipeline, full model losses, eval patch distributions, gradients of all 164 parameters in fp32 and bf16, single-image `locate` |
| `predict_sspro.py` / `compare_sspro.py` / `compare_runs.py` | the released 7B model on ScreenSpot-Pro samples, per-sample |
| `make_reg_fixture.py` / `torch_ref_reg.py` / `check_reg.py` | the IntentLoc-Embodied path on a small parquet fixture in the Embodied-R1 schema: REG data pipeline (polygon patch labels, target points), losses and all parameter gradients for both `uniform` and `gaussian` targets |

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
  PyTorch 54.0 % / Jittor 56.0 % hit@1, with 1 sample classified differently; the patch-distribution
  total variation is 0.021 (median), the top-1 click point is identical (<1e-3) on 42/50 screenshots
  and crosshair coordinates agree to 0.005 (median). Per sample bf16 noise moves individual
  predictions, as the PyTorch README notes; 50 samples is ±7 % around the checkpoint's full-set 58.7.
* A checkpoint trained here loads in the PyTorch repo with no missing or unexpected keys and gives
  the same predictions (patch-distribution TV 1e-7, identical click points).
* **IntentLoc-Embodied (REG)**: the REG batch (ids, labels, pixel values, polygon patch labels and
  target points) is **bit-identical** to the PyTorch pipeline, including the degenerate cases (a
  polygon covering a single patch, and the two-corner rows that are expanded into a rectangle). With
  both `uniform` and `gaussian` targets, losses and all 164 parameter gradients match within
  PyTorch's own fp32-vs-fp64 error (gradients 9e-7 .. 1.7e-6 norm-relative vs PyTorch's 6.5e-7 ..
  7.0e-7). `gaussian_patch_distribution` alone agrees to 7e-8 (fp32) and 1.4e-7 (bf16) across patch
  grids from 4×5 to 16×90.

## Training

The recipe is the same as the PyTorch implementation: two stages, a warm start that trains only the
IntentLoc head (VLM frozen), then a joint SFT of the whole model with separate learning rates. This
section walks through it from an empty machine.

**Why two stages.** The split exists to make the comparison with GUI-Actor fair. Stage 1 uses exactly
the GUI-Actor corpus and the same backbone, so its output is a drop-in counterpart of GUI-Actor's own
training setup; only stage 2 adds IntentLoc-Grounding-Data (two exposures). This keeps the effect of
the architecture separate from the effect of extra training data.

The split is a fairness device, not a requirement. IntentLoc also trains in a single joint run over a
mixture of GUI-Actor-Data and IntentLoc-Grounding-Data — see
[One-stage alternative](#one-stage-alternative-train-on-the-mixture-directly) at the end of this section.

### Step 0: requirements

- The environment from [Installation](#installation), plus `unzip`.
- Disk: roughly 300 GB for the full GUI-Actor-Data (its UGround images alone are ~240 GB) and ~40 GB
  for IntentLoc-Grounding-Data (20 GB download, 20 GB after conversion).
- GPUs: the released recipe used 8× H20. Fewer GPUs work for a smoke test (`--max_steps`), but keep
  the global batch size at 64 by adjusting `PER_DEVICE_BATCH_SIZE` / `GRAD_ACCUM` (on a single GPU,
  raise `GRAD_ACCUM`; see [Known limitations](#known-limitations) for multi-GPU status here).

### Step 1: download and prepare the data

```bash
bash scripts/prepare_data.sh            # all steps below, idempotent
```

The script performs five steps and prints what it does:

1. **Download [GUI-Actor-Data](https://huggingface.co/datasets/cckevinn/GUI-Actor-Data)** into
   `data/gui_actor/` (1.25M grounding samples from UGround, GUICourse, AMEX, AndroidControl and
   Wave-UI).
2. **Extract its image archives.** UGround is one zip split over six files and AMEX over three parts;
   the script concatenates the parts, then unzips every archive into the layout the data config
   expects:
   ```text
   data/gui_actor/
     uground_bbox.json  guienv_bbox.json  guiact_bbox.json
     amex_bbox.json     androidcontrol_bbox.json  wave_ui_bbox.json
     Uground_images/Uground/images/     guienvs/images/
     GUIAct/web_imgs/                   amex_images/screenshots/
     AndroidControl/tfrecord/images/    Wave-UI/images_fixed/
   ```
3. **Download [IntentLoc-Grounding-Data](https://huggingface.co/datasets/fansunqi/IntentLoc-Grounding-Data)**
   (78,853 samples, parquet with embedded screenshots) into `data/intentloc_grounding_raw/`.
4. **Convert it** with [`scripts/to_gui_actor_format.py`](scripts/to_gui_actor_format.py): the
   screenshots are written out as files and the annotations become GUI-Actor-format JSON.
   ```text
   data/intentloc_grounding/
     images/                            # 78,853 screenshots
     intentloc_grounding_data.json
   ```
5. **Verify the layout** (see Step 2) and print the two environment variables to export.

Useful flags: `--check` (verify only, download nothing), `--skip-download` (reuse what is on disk),
`--skip-extract`, `--limit=N` (convert only N IntentLoc-Grounding-Data samples for a quick run), and
`DATA_ROOT=<dir>` to place everything somewhere other than `./data`. The script is pure bash +
`huggingface_hub` / `datasets` (both in `requirements.txt`), so it is framework-independent.

### Step 2: point the training at the data

Either export the two variables printed by the script:

```bash
export GUI_ACTOR_DATA=$PWD/data/gui_actor
export INTENTLOC_EXTRA_DATA=$PWD/data/intentloc_grounding
```

or pass them per command, as in the examples below. `configs/data/gui_actor_data.yaml` (GUI-Actor data
only, used by stage 1) and `configs/data/gui_actor_data_plus_extra.yaml` (GUI-Actor data ×1 +
IntentLoc-Grounding-Data ×2, used by stage 2) expand these variables and can be edited freely. They
are the same files as in the PyTorch implementation.

Data configs are YAML mixtures. Each entry supports
`sampling_strategy: all | first:N | end:N | random:N | random:P%`, and listing the same file twice
repeats it; that is how the 2× exposure of the additional data is expressed.

### Step 3: check the pipeline before training

A few-step run on the base model verifies data loading, loss, checkpointing and resume:

```bash
NUM_GPUS=1 PER_DEVICE_BATCH_SIZE=1 GRAD_ACCUM=8 \
GUI_ACTOR_DATA=... INTENTLOC_EXTRA_DATA=... \
OUTPUT_DIR=checkpoints/smoke_stage1 bash scripts/train_stage1_warmup.sh --max_steps 10
```

The log should show `crosshair_loss=` and `patch_loss=` at every logging step, and
`checkpoints/smoke_stage1` should contain `checkpoint-10`.

### Step 4: stage 1, warm start (VLM frozen)

One epoch over GUI-Actor-Data, only the IntentLoc head and the new token embeddings are trained:

```bash
GUI_ACTOR_DATA=/path/to/gui_actor \
BASE_MODEL=Qwen/Qwen2.5-VL-7B-Instruct \
OUTPUT_DIR=checkpoints/intentloc_gui_7b_stage1 \
bash scripts/train_stage1_warmup.sh
```

### Step 5: stage 2, joint SFT

Starts from a stage-1 checkpoint and trains all parameters on the joint mixture:

```bash
GUI_ACTOR_DATA=/path/to/gui_actor \
INTENTLOC_EXTRA_DATA=/path/to/intentloc_grounding \
STAGE1_CKPT=checkpoints/intentloc_gui_7b_stage1/checkpoint-16000 \
OUTPUT_DIR=checkpoints/intentloc_gui_7b_stage2 \
bash scripts/train_stage2_sft.sh
```

Both scripts accept extra `train.py` arguments, e.g. `--max_steps`, `--save_steps`,
`--intentloc_num_layers`, `--use_crosshair False` (vanilla cross-attention),
`--use_dual_visual_fusion False` (raw visual features only), `--crosshair_loss_weight`. Training
resumes automatically from the latest `checkpoint-*` in `OUTPUT_DIR`. They launch with
`mpirun -np $NUM_GPUS python train.py`; set `MPIRUN_ARGS=--allow-run-as-root` when running as root,
and see [Known limitations](#known-limitations) for the status of multi-GPU training here.

What replaces the PyTorch training stack (the recipes — global batch, LRs, schedules, loss weights —
are the same):

| PyTorch | here |
|---|---|
| HF `Trainer` | `IntentLocTrainer`: epoch loop, gradient accumulation, global-norm clipping, logging, `save_steps` + automatic resume from the latest `checkpoint-*` |
| DeepSpeed ZeRO-3 | data-parallel MPI (gradients averaged with `mpi_all_reduce`) + AdamW with **fp32 master weights** and ZeRO-1-style sharded fp32 states (`--shard_optimizer True`). Full-parameter stage 2 of a 7B model therefore needs ~3-4 bytes/param of optimizer state per rank, not the ~1/8 of ZeRO-3 — see `optim.py`. |
| bf16 + TF32 | `--bf16 True` (weights bf16, all reductions/sums in fp32) |
| flash-attn / SDPA | `intentloc_jt.ops.attention`: exact softmax attention, fp32 logits, query-chunked so the `[H, L, S]` score matrix never exceeds a fixed memory budget, with recompute-in-backward for training |
| liger-kernel | not needed: the LM loss is computed only over the valid (shifted) tokens, without materializing the full `[tokens, vocab]` logits |

Checkpoints are written as `checkpoint-<step>/` with `config.json`, sharded `safetensors`,
tokenizer + processor files, `optimizer.pkl.rank<r>` shards and `trainer_step.pkl`; the main
`save_pretrained` output is the HF layout the PyTorch repo reads.

### One-stage alternative: train on the mixture directly

The two-stage schedule is not required to train IntentLoc. A single joint run over
GUI-Actor-Data and IntentLoc-Grounding-Data also works, and is simpler: it starts from the base VLM,
trains every parameter from the first step, and needs no stage-1 checkpoint. Use the same mixture
config as stage 2 with `--tune_backbone True`:

```bash
GUI_ACTOR_DATA=/path/to/gui_actor \\
INTENTLOC_EXTRA_DATA=/path/to/intentloc_grounding \\
BASE_MODEL=Qwen/Qwen2.5-VL-7B-Instruct \\
OUTPUT_DIR=checkpoints/intentloc_gui_7b_mixed \\
bash scripts/train_stage1_warmup.sh \\
  --data_path configs/data/gui_actor_data_plus_extra.yaml --tune_backbone True
```

The trade-off is the one described above: the mixture is the cheaper recipe to run, but the result is
no longer a controlled comparison against GUI-Actor, because the additional data is present from the
first step. Also note that stage 1's learning rates (5e-5) are tuned for training the head with a
frozen backbone; for a full-parameter run use stage 2's rates instead, e.g.

```bash
  --learning_rate 5e-6 --learning_rate_head 1e-6 --learning_rate_crosshair 5e-5 \\
  --lm_loss_weight 1.0 --patch_loss_weight 0.5 --lr_scheduler_type linear --warmup_ratio 0.1
```

### Data format

Both sources end up in the [GUI-Actor](https://github.com/microsoft/GUI-Actor) JSON format:

```json
{
  "image": "relative/path/or/absolute/path.png",
  "conversations": [
    {"from": "human", "value": "<image> click the search button"},
    {"from": "gpt", "value": "pyautogui.click(x=0.6312, y=0.3396)",
     "recipient": "os", "end_turn": true,
     "bbox_gt": [0.5765, 0.3263, 0.6859, 0.3527]}
  ]
}
```

Coordinates and boxes are normalized to [0, 1]. Click coordinates are replaced by the placeholder
tokens, and the patches intersecting `bbox_gt` form the target patch distribution.

## IntentLoc-Embodied: natural-image pointing

The same architecture applies beyond GUI screenshots. **IntentLoc-Embodied-3B** is trained on the
RoboRefIt referring-expression grounding corpus of cluttered indoor scenes, where a model must click
the object a phrase refers to rather than a UI element. It reaches **88.4%** point-in-region accuracy
on the official RoboRefIt 2K test split.

| | |
|---|---|
| Backbone | Qwen2.5-VL-3B-Instruct |
| Weight | [🤗 fansunqi/IntentLoc-Embodied-3B](https://huggingface.co/fansunqi/IntentLoc-Embodied-3B) |
| Training data | RoboRefIt train split, 35,000 referring expressions |
| Target | Gaussian patch distribution (σ = 1.5 patches) instead of the uniform box target of Eq. (6) |
| RoboRefIt 2K | 88.4 (1768/2000) |

The Gaussian target is the difference from the GUI recipe: it is what makes the same architecture work
for natural images, where targets are small and often curved rather than rectangular. Both targets are
supported (`--target_distribution uniform|gaussian`), and the uniform variant is a useful ablation.

### Step 0: requirements

Same environment as the GUI part, and roughly 16 GB of disk for the training split. The REG path reads
parquet through `datasets`, which `requirements.txt` installs.

### Step 1: download the data

```bash
bash scripts/prepare_embodied_data.sh
```

Three steps, all idempotent:

1. **RoboRefIt 2K test split** (the benchmark) from
   [IffYuan/Roborefit](https://huggingface.co/datasets/IffYuan/Roborefit) into
   `data/embodied/roborefit/data/`. Two parquet shards of 1,000 samples each.
2. **RoboRefIt 35K training split** from
   [IffYuan/Embodied-R1-Dataset](https://huggingface.co/datasets/IffYuan/Embodied-R1-Dataset) into
   `data/embodied/train/roborefit/`.
3. **Verify**: checks that both test shards have 1,000 rows and the training split has 35,000.

Flags: `--benchmark-only` (skip the 15 GB training split), `--check` (verify an existing layout),
`EMBODIED_ROOT=<dir>` to put everything elsewhere. The script is the same one as in the PyTorch
implementation (pure bash + `huggingface_hub`).

Two things to watch out for:

- The benchmark lives under `data/` inside the HF repo, so the files are
  `<root>/data/test-00000-of-00002.parquet` and `...-00001-...`. Passing only one of them, or the 1K
  `test.parquet` that ships inside the training-data release, silently changes the sample count.
- Do not resize the screenshots. Unlike the GUI benchmarks there is no 3200×1800 pre-resize; images
  go in at native resolution, bounded by the processor's `max_pixels`.

### Step 2: point the training at the data

```bash
export EMBODIED_DATA=$PWD/data/embodied/train/roborefit
```

`configs/data/roborefit_35k.yaml` expands this variable. By default it lists the single 35K shard.

### Step 3: stage 1, warm start (VLM frozen)

```bash
BASE_MODEL=Qwen/Qwen2.5-VL-3B-Instruct \
OUTPUT_DIR=checkpoints/intentloc_embodied_3b_stage1 \
NUM_GPUS=1 bash scripts/train_embodied_stage1.sh
```

One epoch over the 35K training split. The PyTorch recipe is 2,188 optimizer steps at batch 16 on
2× H20; on one GPU raise `GRAD_ACCUM` to keep the same global batch (see
[Known limitations](#known-limitations) for the multi-GPU status here).

### Step 4: stage 2, joint SFT with the Gaussian target

```bash
STAGE1_CKPT=checkpoints/intentloc_embodied_3b_stage1/checkpoint-2188 \
TARGET_DISTRIBUTION=gaussian \
OUTPUT_DIR=checkpoints/intentloc_embodied_3b_stage2 \
NUM_GPUS=1 bash scripts/train_embodied_stage2.sh
```

One epoch (2,188 steps). This is the recipe that produces the released checkpoint. Use
`TARGET_DISTRIBUTION=uniform` for the ablation.

### Step 5: evaluate

```bash
bash scripts/eval_roborefit.sh checkpoints/intentloc_embodied_3b_stage2 data/embodied/roborefit 0
```

A prediction counts as correct when the predicted point falls inside the target region, following the
Embodied-R1 protocol. The script prints accuracy and writes per-sample predictions, boxes and
crosshairs to `results/roborefit/<run>/predictions.json`.

### REG data format

`intentloc_jt/embodied_dataset.py` reads the Embodied-R1 parquet layout directly (embedded image,
referring expression, segmentation polygon in original-image pixels):

```json
{"id": "...", "problem": "<image>\nProvide one or more points ... the red cup",
 "answer": "<type>point_rec</type>{\"segmentation\": [[x, y], ...]}",
 "images": ["<encoded image>"], "data_type": "point_rec"}
```

The polygon becomes the uniform target (patches whose center it covers, via
`dataset.patch_labels_from_polygon`), and its representative interior point is used for the Gaussian
target and for the placeholder click coordinates.

## Jittor issues found and how they are handled

The port needed a few workarounds inside Jittor 1.3.11; each is documented in the source.

* **bf16 GEMM crash.** Jittor 1.3.11 dispatches bf16 `@` to `cublasGemmEx` with
  `CUBLAS_COMPUTE_16F`, which cuBLAS rejects for bf16 operands; for small row counts (e.g. 1×3584 @
  3584×3584) it segfaults/SIGFPEs. `ops.matmul` therefore upcasts low-precision operands to fp32 and
  uses a valid fp32/TF32 GEMM (bf16 values are exact in both), which equals a bf16 GEMM with fp32
  accumulation.
* **No FlashAttention / SDPA on CUDA.** `ops.attention` implements exact attention with fp32 logits,
  query chunking and a custom backward that recomputes the score matrix. (This is also why fp32 is
  faster here than in PyTorch — see [Speed](#speed-fp32-jittor-vs-pytorch).)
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
assets/                   teaser and architecture figures used in this README
src/intentloc_jt/
  modeling_intentloc.py   IntentLoc head + Qwen2.5-VL wrapper (training forward, single-pass locate)
  qwen2_5_vl.py           Qwen2.5-VL vision tower + language model in Jittor
  ops.py                  numerically faithful ops: fp32-accumulating matmul/softmax/norm, attention
  checkpoint.py           HF config + sharded safetensors I/O (torch-free)
  dataset.py              GUI-Actor-format grounding dataset and collator (numpy)
  embodied_dataset.py     RoboRefIt / Embodied-R1 parquet REG dataset
  vision_process.py       qwen_vl_utils equivalent (image loading / smart_resize)
  trainer.py              training loop: per-module learning rates, length-grouped sampling, loss logging
  optim.py                AdamW with fp32 master weights, rank-sharded state
  inference.py            prompt construction and patch distribution -> click point
  constants.py            special tokens, prompts and chat templates (identical to the original repo)
train.py                  training entry point (both stages)
eval/screenspot_pro.py    ScreenSpot-Pro evaluation (GUI)
eval/roborefit.py         RoboRefIt evaluation (natural images)
configs/                  data mixtures (identical to the original repo)
scripts/
  setup_env.sh            create the conda environment (Jittor, no PyTorch)
  prepare_data.sh         download GUI-Actor-Data + IntentLoc-Grounding-Data, extract, convert, verify
  prepare_embodied_data.sh  download the RoboRefIt benchmark + 35K training split, verify
  to_gui_actor_format.py  parquet -> images + GUI-Actor-format training JSON
  train_stage1_warmup.sh  stage-1 launcher
  train_stage2_sft.sh     stage-2 launcher
  train_embodied_stage{1,2}.sh  IntentLoc-Embodied launchers
  eval_screenspot_pro.sh  evaluation launcher
  eval_roborefit.sh       RoboRefIt evaluation launcher
tools/parity/             PyTorch-vs-Jittor comparison harnesses
tests/                    unit tests (attention op, head, checkpoint I/O, optimizer, click post-processing)
```

## Tests

```bash
PYTHONPATH=src python -m pytest tests/          # 22 tests: attention op (fwd/bwd, chunking, masking,
                                                # dropout), IntentLoc head (uniform + Gaussian targets),
                                                # checkpoint I/O, AdamW vs a float64 reference,
                                                # schedules, sampling, click regions
```

A training run on a tiny model (3 samples, 12 steps, stage-2 style losses) drives the LM loss from
11.90 to 10.46, and the resulting checkpoint loads in the PyTorch repo with no missing or unexpected
keys and reproduces the same predictions (patch-distribution TV 1e-7, identical click points). The
same smoke test on the REG path (`--task reg --target_distribution gaussian`) drives the patch loss
from 1.93 to 0.50, writes a checkpoint whose `config.json` carries the Gaussian setting, and
`eval/roborefit.py` runs on it end to end.

## Known limitations

* **Multi-GPU training is implemented but not validated end-to-end here.** The trainer uses Jittor's
  MPI backend (data-parallel gradient averaging, sharded optimizer state, broadcast after each step),
  and `mpirun -n N python train.py` is the documented entry point; in this environment (running as
  root with conda-forge OpenMPI on 2× H20) a 2-rank job hung during startup, so only single-GPU
  training was exercised. Use `--gradient_accumulation_steps` to reach the recipe's global batch on
  one device. There is no ZeRO-3 parameter partitioning, so full fine-tuning of 7B needs
  (2 bytes/param weights + 12 bytes/param optimizer state, shared across ranks) of device memory.
  Stage 1 (head only) is cheap.
* Video inputs and `generate()` are not supported (the original model does not use them either:
  inference is a single forward pass with the placeholder token in the prompt).
* fp16 checkpoints are not read (the released model is bf16).
* `tools/convert_legacy_checkpoint.py` (rewriting pre-release checkpoints into the released layout) is
  not ported: the loader remaps the old key names on the fly, so pre-release checkpoints can be loaded
  and evaluated directly, but no converted copy is written.

## Citation

If you find our work useful, please cite:

```bibtex
@misc{fan2026reframingguigroundingintentlevel,
      title={Reframing GUI Grounding as Intent-Level Object Detection}, 
      author={Sunqi Fan and Lingshan Chen and Shilong Liu and Xin Lai and Chengquan Zhang and Zhiguang Liu and Meng-Hao Guo and Shi-Min Hu},
      year={2026},
      eprint={2612.32063},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.32063}, 
}
```

## Acknowledgements

This code builds on [GUI-Actor](https://github.com/microsoft/GUI-Actor) (data pipeline and training
utilities, MIT License) and [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL). Crosshair Attention is
inspired by [SMCA](https://arxiv.org/abs/2101.07448), and the encoder–decoder design by
[GroundingDINO](https://github.com/IDEA-Research/GroundingDINO). The implementation is a line-by-line
port of the official PyTorch release to [Jittor](https://github.com/Jittor/jittor).
