# Day 15 (Part 2): Deploying & Benchmarking Meta's Muse Glimmer 1.5 (30B) on an NVIDIA L4 GPU

**The core idea:** Meta's **Muse Glimmer 1.5 (`~29.6B` dense multimodal, Apache 2.0)** packs three architectural tricks — **3:1 Sliding Window + Global NoPE attention**, **16:1 GQA (`2` KV heads)**, and **DFlash-2 block-diffusion speculative decoding** — so a `30B` vision-reasoning model runs at **`40.5 tok/s`** and nearly matches Meta's `80%` `BF16` `MMMU Pro` score on a single budget **`22.5 GB` NVIDIA L4**.

---

## 1. Architecture at a Glance (`meta-models/Muse-Glimmer-1.5-30B`)

| Component | Parameters / Spec | Why It Matters |
| :--- | :---: | :--- |
| **FFN (`SwiGLU`, `52` layers, `6656 → 19968`)** | `~20.7 B` (~70%) | Gated `value × gate` multiplication stops cross-feature leakage |
| **Attention (`32` Q heads, `2` KV heads)** | `~4.4 B` (~15%) | **16:1 GQA** + `QK-Norm` + Gated Attention slashes KV cache |
| **3:1 Hybrid Attention (`39` SWA + `13` Global)** | `2,048` local / `1M` global | Local layers use `RoPE` and drop old KVs; Global layers use `NoPE` for 1M recall |
| **Embeddings + LM Head (`202,048` vocab)** | `~2.7 B` (~9%) | Shared `6,656`-dim space for text, images, and video |
| **Vision Encoder (`ViT-G/14`, `mmproj`)** | `~1.8 B` (~6%) | Unified token stream (no side-bolted cross-attention like Llama 3.2 Vision) |
| **Companion Drafter (`DFlash-2`)** | `~2.8 B` (`1.8 GB` INT4) | Parallel block-diffusion drafting (`15` tokens at once) verified by the `30B` model |

---

## 2. Live NVIDIA L4 GPU Benchmark (`22.5 GB` VRAM · `300 GB/s`)

We compiled `llama.cpp` with CUDA `13.0` on a Google Colab **NVIDIA L4 (`23,034 MiB`)** and ran `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`14.2 GB`) + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`1.8 GB`) on the exact same `200`-token coding prompt (`temp=0.0`, 100% identical deterministic output).

![Live NVIDIA L4 GPU Results](muse_glimmer_l4_results.png)

| Mode | Speed (`tok/s`) | Wall Time (`200` toks) | VRAM Used | Key Observation |
| :--- | :---: | :---: | :---: | :--- |
| **Standard Decode (`30B INT4`)** | `15.8 tok/s` | `12.63s` | `14.7 GB` | Capped by L4's `300 GB/s ÷ 14.2 GB` bandwidth ceiling |
| **`DFlash-2` Block Diffusion** | **`40.5 tok/s`** (**`2.57×`**) | **`4.91s`** | `17.1 GB` (`5.4 GB` free) | Averaged **`3.96` accepted tokens/step** (`74%` pos-1 → `6%` pos-15) |

- **Live `1:3` VRAM Proof:** `llama.cpp` allocated exactly **`104 MiB`** of `FP16` KV cache for `2,048` tokens — split **`26 MiB` (`13` Global) + `78 MiB` (`39` SWA)** — literally exposing the `1:3` hybrid ratio in real VRAM!

---

## 3. Live `MMMU Pro` (10-Options) Multimodal Replication

We added the `1.8B` Vision Encoder (`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`) and evaluated **15 real `MMMU/MMMU_Pro` (`standard (10 options)`)** questions live on the L4 against Meta's published **`80.0%`** (`BF16`, `xhigh` reasoning; blind guessing floor = `10.0%`).

| Setting | Score | Completed-Only Score | Key Finding |
| :--- | :---: | :---: | :--- |
| **Run 1 (`max_tokens = 1,024`, `medium`)** | `8 / 15` (`53.3%`) | `8 / 11` (`72.7%`) | `4` hard STEM questions truncated mid-thought (`pred=?`) |
| **Run 2 (4 STEM retries at `max_tokens = 4,096`)** | **`11 / 15` (`73.3%`)** | **`11 / 14` (`78.6%`)** | Recovered **`+3/4` (`+20%`!)** — Q09 (`1,962` toks), Q10 (`1,016` toks), Q12 (`3,538` toks) all passed! |
| **Meta Published (`BF16`, `xhigh`)** | `80.0%` | `80.0%` | `14.2 GB INT4` on one budget L4 nearly matched full `BF16`! |

**PM & Engineering Takeaway:** Tight `max_tokens` caps silently destroy reasoning-model accuracy — giving those 4 STEM diagrams room to finish thinking boosted accuracy by **`+20` percentage points** with zero weight changes.

---

## Try It

```bash
# 1. Build llama.cpp with CUDA and race Standard vs. DFlash-2
python run_muse_glimmer.py

# 2. Evaluate live MMMU_Pro (10-options) against a running llama-server
python eval_mmmu_pro.py --url http://127.0.0.1:18080/v1/chat/completions --num-questions 15 --max-tokens 4096
```
