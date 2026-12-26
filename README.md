# Day 15 (Part 2): Meta's Muse Glimmer 1.5 (30B) on an NVIDIA L4

## For Humans

Deploying Meta's `30B` multimodal **Muse Glimmer 1.5** (`INT4`, `14.2 GB`) on a single budget **`22.5 GB` NVIDIA L4**—hitting **`40.5 tok/s`** with `DFlash-2` speculative decoding and **`78.6%`** completed `MMMU Pro` accuracy.

### Core Intuition
- **3:1 Hybrid Attention + 16:1 GQA:** `39` local sliding-window (`2,048`) layers + `13` global `NoPE` layers with just `2` KV heads kept `2,048`-token `FP16` KV cache at **`104 MiB`** (`26 MiB` global + `78 MiB` SWA).
- **DFlash-2 block diffusion:** A tiny `1.8 GB` companion drafter guesses `15` tokens in parallel for the `30B` model to verify in one pass, breaking the L4's `300 GB/s` bandwidth ceiling (`3.96` accepted tokens/step, identical deterministic output at `temp=0.0`).

![Live NVIDIA L4 GPU Results](muse_glimmer_l4_results.png)

### Headline NVIDIA L4 Results (`22.5 GB` VRAM · `300 GB/s`)

| Benchmark | Mode | Result | Key Takeaway |
| :--- | :--- | :---: | :--- |
| **Speed (`200` toks)** | Standard `30B INT4` | `15.8 tok/s` (`12.63s`, `14.7 GB`) | Bandwidth-bound (`300 GB/s ÷ 14.2 GB`) |
| **Speed (`200` toks)** | **`DFlash-2` Diffusion** | **`40.5 tok/s`** (`4.91s`, `17.1 GB`) | **`2.57×` faster**, `5.4 GB` VRAM free |
| **`MMMU Pro` (15 Qs)** | `max_tokens=1,024` | `8/15` (`53.3%`, `72.7%` completed) | `4` STEM problems truncated mid-thought |
| **`MMMU Pro` (15 Qs)** | **Retries at `4,096`** | **`11/15` (`73.3%`, `78.6%` completed)** | **`+20%`** lift; nearly matched Meta's `80.0%` `BF16` |

---

## For Agents

👉 Read **[AGENT_REPLICATE.md](./AGENT_REPLICATE.md)** for exact hardware prerequisites, install commands, `llama.cpp` CUDA build steps, evaluation commands, and file layout.
