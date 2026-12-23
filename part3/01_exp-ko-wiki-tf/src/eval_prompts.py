"""Batch prompt generation & repetition/collapse audit matching Part 2's 20 prompts.

Generates multiple seeded samples per prompt without cherry-picking, computes objective
quality diagnostics (EOS termination rate, length stats, 4-gram repetition ratio),
and saves both JSONL and Markdown for side-by-side comparison with Part 2 NPLM.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import torch
from tokenizers import Tokenizer

from build_tokenizer import sha256_file
from encode import DEFAULT_TOKENIZER_PATH
from generate import generate_tokens
from model_tf import ModernGPT, TransformerConfig
from train import resolve_device

# Exact 20 prompts used in Part 2 NPLM blog evaluation (nplm-paragraphs-1000-20261026)
PART2_PROMPTS: tuple[str, ...] = (
    "서울은",
    "대한민국의 수도는",
    "부산은",
    "제주도는",
    "한강은",
    "한국의 역사는",
    "조선 시대에는",
    "이 도시는",
    "이 지역의 인구는",
    "이 학교는",
    "이 회사는",
    "이 작품은",
    "이 영화는",
    "이 음악은",
    "과학 기술은",
    "컴퓨터는",
    "그는",
    "1987년에는",
    "2025년에는",
    "2037년에는",
)


def ngram_repetition_rate(token_ids: Sequence[int], n: int = 4) -> float:
    """Fraction of n-grams that are repeats (0.0 = all unique, closer to 1.0 = loop collapse)."""
    if len(token_ids) < n:
        return 0.0
    ngrams = [tuple(token_ids[i : i + n]) for i in range(len(token_ids) - n + 1)]
    return 1.0 - (len(set(ngrams)) / len(ngrams))


def run_prompt_suite(
    checkpoint_path: Path | str,
    tokenizer_path: Path | str = DEFAULT_TOKENIZER_PATH,
    prompts: Sequence[str] = PART2_PROMPTS,
    samples_per_prompt: int = 3,
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 50,
    base_seed: int = 0,
    device_arg: str = "auto",
) -> dict[str, Any]:
    ckpt_path = Path(checkpoint_path)
    device = resolve_device(device_arg)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    ckpt_sha = sha256_file(ckpt_path)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = TransformerConfig(**ckpt["config"])
    model = ModernGPT(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    records: list[dict[str, Any]] = []
    eos_stopped = 0
    rep4_sum = 0.0
    gen_len_sum = 0

    for p_idx, prompt in enumerate(prompts):
        prompt_ids = tokenizer.encode(prompt).ids if prompt else []
        for s_idx in range(samples_per_prompt):
            seed = base_seed + p_idx * 1000 + s_idx
            full_ids = generate_tokens(
                model,
                prompt_ids=prompt_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                seed=seed,
                device=device,
            )
            gen_ids = full_ids[len(prompt_ids) :]
            hit_eos = len(gen_ids) < max_new_tokens
            rep4 = ngram_repetition_rate(gen_ids, n=4)
            text = tokenizer.decode(full_ids, skip_special_tokens=True)

            eos_stopped += int(hit_eos)
            rep4_sum += rep4
            gen_len_sum += len(gen_ids)

            records.append(
                {
                    "prompt_index": p_idx,
                    "prompt": prompt,
                    "sample_index": s_idx,
                    "seed": seed,
                    "generated_tokens": len(gen_ids),
                    "stopped_by_eos": hit_eos,
                    "rep4_rate": round(rep4, 4),
                    "text": text,
                }
            )

    total = max(len(records), 1)
    summary = {
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "checkpoint_step": int(ckpt.get("step", -1)),
        "num_prompts": len(prompts),
        "samples_per_prompt": samples_per_prompt,
        "total_samples": len(records),
        "temperature": temperature,
        "top_k": top_k,
        "max_new_tokens": max_new_tokens,
        "eos_stop_rate": round(eos_stopped / total, 4),
        "avg_generated_tokens": round(gen_len_sum / total, 2),
        "avg_rep4_rate": round(rep4_sum / total, 4),
    }
    return {"summary": summary, "samples": records}


def write_outputs(result: dict[str, Any], out_dir: Path, prefix: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"{prefix}.jsonl"
    md_path = out_dir / f"{prefix}.md"

    with jsonl_path.open("w", encoding="utf-8") as f:
        for rec in result["samples"]:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    s = result["summary"]
    lines = [
        f"# Prompt Suite Generation ({prefix})",
        "",
        f"- Checkpoint: `{s['checkpoint']}` (step `{s['checkpoint_step']}`)",
        f"- Settings: `temperature={s['temperature']}`, `top_k={s['top_k']}`, `max_new_tokens={s['max_new_tokens']}`",
        f"- Diagnostics ({s['total_samples']} samples): "
        f"`eos_stop_rate={s['eos_stop_rate']*100:.1f}%`, "
        f"`avg_gen_tokens={s['avg_generated_tokens']}`, "
        f"`avg_4gram_rep={s['avg_rep4_rate']*100:.2f}%`",
        "",
    ]
    current_prompt: str | None = None
    for rec in result["samples"]:
        if rec["prompt"] != current_prompt:
            current_prompt = rec["prompt"]
            lines.append(f"## {rec['prompt_index'] + 1}. {current_prompt or '(무조건 생성)'}")
            lines.append("")
        lines.append(
            f"- **seed={rec['seed']}** (tokens={rec['generated_tokens']}, "
            f"eos={rec['stopped_by_eos']}, rep4={rec['rep4_rate']*100:.1f}%): {rec['text']}"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return jsonl_path, md_path


def main() -> None:
    p = argparse.ArgumentParser(description="Run Part 2's 20-prompt generation suite.")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER_PATH)
    p.add_argument("--samples-per-prompt", type=int, default=3)
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--out-dir", type=Path, default=Path("reports"))
    p.add_argument("--prefix", type=str, default="prompt_suite")
    args = p.parse_args()

    res = run_prompt_suite(
        args.checkpoint,
        tokenizer_path=args.tokenizer,
        samples_per_prompt=args.samples_per_prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        base_seed=args.seed,
        device_arg=args.device,
    )
    jsonl_path, md_path = write_outputs(res, args.out_dir, args.prefix)
    s = res["summary"]
    print(
        f"[PROMPTS] {s['total_samples']} samples | eos={s['eos_stop_rate']*100:.1f}% | "
        f"avg_tok={s['avg_generated_tokens']} | rep4={s['avg_rep4_rate']*100:.2f}%"
    )
    print(f"[PROMPTS] Saved -> {jsonl_path} & {md_path}")


if __name__ == "__main__":
    main()
