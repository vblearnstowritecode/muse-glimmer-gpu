"""
Deploy & Benchmark Meta's Muse Glimmer 1.5 (30B, QAD INT4 GGUF + DFlash-2 Drafter)
live on a Colab NVIDIA GPU using llama.cpp.

Runs two live apples-to-apples generations on the exact same coding prompt:
  1. Standard autoregressive decode (30B Q4_K alone)
  2. DFlash-2 Block-Diffusion Speculative Decoding (30B Q4_K + 1.9 GB DFlash-2 drafter)
"""

import os
import re
import subprocess
import sys
import time


def run(cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    print(f"\n$ {cmd}", flush=True)
    proc = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    if proc.stdout:
        print(proc.stdout[-3000:], flush=True)
    if proc.stderr:
        print(proc.stderr[-3000:], file=sys.stderr, flush=True)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed (exit {proc.returncode}): {cmd}")
    return proc


def main() -> None:
    print("=== 1. GPU CHECK ===", flush=True)
    run("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")

    print("\n=== 2. INSTALL FAST HF DOWNLOADER ===", flush=True)
    run("pip install -q huggingface_hub hf_transfer")
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

    print("\n=== 3. BUILD LLAMA.CPP WITH CUDA ===", flush=True)
    llama_dir = "/content/llama.cpp"
    if not os.path.exists(f"{llama_dir}/build/bin/llama-cli"):
        if not os.path.exists(llama_dir):
            run(f"git clone --depth 1 https://github.com/ggml-org/llama.cpp.git {llama_dir}")
        run(
            f"cmake -S {llama_dir} -B {llama_dir}/build "
            f"-DGGML_CUDA=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF"
        )
        run(f"cmake --build {llama_dir}/build --target llama-cli llama-completion -j$(nproc)", check=False)
        if not os.path.exists(f"{llama_dir}/build/bin/llama-cli"):
            run(f"cmake --build {llama_dir}/build --target llama-cli -j$(nproc)")

    cli_bin = (
        f"{llama_dir}/build/bin/llama-completion"
        if os.path.exists(f"{llama_dir}/build/bin/llama-completion")
        else f"{llama_dir}/build/bin/llama-cli"
    )
    print(f"Using binary: {cli_bin}", flush=True)

    print("\n=== 4. DOWNLOAD MUSE GLIMMER 1.5 (INT4 Q4_K + DFLASH-2) ===", flush=True)
    from huggingface_hub import hf_hub_download

    t0 = time.time()
    model_path = hf_hub_download(
        repo_id="meta-models/Muse-Glimmer-1.5-30B-GGUF",
        filename="Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
    )
    draft_path = hf_hub_download(
        repo_id="meta-models/Muse-Glimmer-1.5-30B-GGUF",
        filename="dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
    )
    print(f"Downloaded both GGUF files in {time.time() - t0:.1f}s!", flush=True)
    print(f"  Model: {model_path}", flush=True)
    print(f"  Draft: {draft_path}", flush=True)

    prompt = (
        "Write a clean, well-commented Python function `paged_block_allocator(num_blocks, block_size)` "
        "that simulates allocating and freeing fixed-size KV-cache blocks for multiple users, "
        "and explain in 3 short bullet points why it reduces GPU VRAM fragmentation."
    )

    print("\n=== 5. TEST A: STANDARD DECODE (NO DFLASH) ===", flush=True)
    cmd_std = (
        f'{cli_bin} -m "{model_path}" '
        f'-ngl 999 -fa on -c 4096 -n 256 --temp 0.0 --no-display-prompt '
        f'-p "{prompt}"'
    )
    t_a = time.time()
    res_std = run(cmd_std, check=False)
    dur_a = time.time() - t_a
    print(f"Test A wall time: {dur_a:.2f}s", flush=True)

    print("\n=== 6. TEST B: DFLASH-2 BLOCK-DIFFUSION SPECULATIVE DECODING ===", flush=True)
    cmd_dflash = (
        f'{cli_bin} -m "{model_path}" '
        f'--model-draft "{draft_path}" --spec-type draft-dflash --spec-draft-n-max 15 '
        f'-ngld 999 -ngl 999 -fa on -c 4096 -n 256 --temp 0.0 --no-display-prompt '
        f'-p "{prompt}"'
    )
    t_b = time.time()
    res_df = run(cmd_dflash, check=False)
    dur_b = time.time() - t_b
    print(f"Test B wall time: {dur_b:.2f}s", flush=True)

    print("\n=== 7. DONE ===", flush=True)


if __name__ == "__main__":
    main()
