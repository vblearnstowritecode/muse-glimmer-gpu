# Agent Replication Guide: `muse-glimmer-gpu`

Exact instructions to build `llama.cpp` with CUDA, race `Muse-Glimmer-1.5-30B` Standard vs. `DFlash-2` block-diffusion decoding, and evaluate `MMMU Pro` (10-options) on a single 24 GB GPU.

## Prerequisites & Hardware
- **GPU:** NVIDIA GPU with ≥22.5 GB VRAM (originally verified on Google Colab **NVIDIA L4**, `23,034 MiB`, CUDA `13.0`).
- **Build tools:** `git`, `cmake`, `nvcc` (CUDA toolkit), C++ compiler.
- **Model files (GGUF):**
  - `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`14.2 GB`)
  - `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`1.8 GB`)
  - `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (`1.8B` Vision Encoder for `MMMU Pro`)

## Environment Setup
```bash
pip install requests datasets pillow huggingface_hub
```

## 1. Build `llama.cpp` & Race Standard vs. `DFlash-2` (CUDA)
```bash
python run_muse_glimmer.py
```
Compiles `llama.cpp` with CUDA, downloads the GGUFs if needed, and runs the deterministic (`temp=0.0`, `200`-token coding prompt) speed and VRAM comparison (`15.8 tok/s` Standard vs. `40.5 tok/s` `DFlash-2`).

## 2. Evaluate `MMMU/MMMU_Pro` (10-Options)
Start `llama-server` with the main GGUF + `mmproj` vision projector on port `18080`, then run:
```bash
python eval_mmmu_pro.py \
  --url http://127.0.0.1:18080/v1/chat/completions \
  --num-questions 15 \
  --max-tokens 4096 \
  --reasoning-effort medium
```
Note: Lowering `--max-tokens` to `1024` reproduces the STEM mid-thought truncation drop (`8/15` vs. `11/15`).

## Key File Map
- `run_muse_glimmer.py` — End-to-end `llama.cpp` CUDA build and Standard vs. `DFlash-2` benchmark runner.
- `eval_mmmu_pro.py` — Multimodal `MMMU/MMMU_Pro` (`standard (10 options)`) HTTP evaluator against `llama-server`.
- `muse_glimmer_l4_results.png` — Live NVIDIA L4 speed, VRAM, and `MMMU Pro` results chart.
