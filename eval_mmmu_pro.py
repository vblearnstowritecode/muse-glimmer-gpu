"""
Live MMMU_Pro (10-options) Multimodal Replication for Meta's Muse Glimmer 1.5 (30B INT4).

Runs against a local `llama-server` serving:
  - Target model:  Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf (14.2 GB VRAM)
  - Vision tower:  mmproj-Muse-Glimmer-1.5-30B-INT4.gguf (1.8B ViT-G/14)
  - Drafter:       dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf (DFlash-2 block diffusion)
"""

import argparse
import ast
import base64
import io
import re
import time
import requests
from datasets import load_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:18080/v1/chat/completions")
    parser.add_argument("--num-questions", type=int, default=15)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--reasoning-effort", default="medium")
    args = parser.parse_args()

    ds = load_dataset("MMMU/MMMU_Pro", "standard (10 options)", split="test", streaming=True)
    letters = "ABCDEFGHIJ"
    correct = 0
    total = 0
    t0 = time.time()

    for row in ds:
        if total >= args.num_questions:
            break
        img = row.get("image_1")
        if img is None:
            continue

        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        opts = row["options"]
        if isinstance(opts, str):
            opts = ast.literal_eval(opts)
        opt_lines = "\n".join(f"{letters[i]}. {o}" for i, o in enumerate(opts))
        prompt = (
            f"{row['question']}\n\nOptions:\n{opt_lines}\n\n"
            "Think concisely, then end your reply with exactly: Final Answer: X (where X is a single letter A-J)."
        )

        payload = {
            "model": "muse-glimmer-1.5",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": prompt},
                ],
            }],
            "temperature": 0.0,
            "max_tokens": args.max_tokens,
            "chat_template_kwargs": {"reasoning_effort": args.reasoning_effort},
        }
        resp = requests.post(args.url, json=payload, timeout=240).json()
        msg = resp["choices"][0]["message"]
        content = msg.get("content") or ""
        usage = resp.get("usage", {})

        m = re.search(r"Final Answer:\s*([A-J])\b", content, re.I)
        if not m:
            m = re.search(r"\b([A-J])\b", content.strip()[-20:])
        pred = m.group(1).upper() if m else "?"
        gold = str(row["answer"]).strip().upper()
        ok = pred == gold
        correct += int(ok)
        total += 1
        print(
            f"Q{total:02d} [{row.get('subject', '?')}] pred={pred} gold={gold} "
            f"{'PASS' if ok else 'FAIL'} (comp_toks={usage.get('completion_tokens')})",
            flush=True,
        )

    elapsed = time.time() - t0
    print(f"\nMMMU_Pro (10-options): {correct}/{total} = {100*correct/total:.1f}% in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
