"""Controlled Temperature Sweep evaluation for ModernGPT checkpoints.

Evaluates a single checkpoint across multiple temperatures (default: 0.0, 0.3, 0.7, 1.0, 1.3)
using identical prompts and seeds to quantify:
- EOS stop rate (whether the model terminates naturally within max_new_tokens)
- Average generated token length
- 4-gram repetition rate (rep4 — catches greedy/low-T repetition collapse)
- Distinct-2 ratio (unique bigrams / total bigrams — measures lexical diversity)
- Sample outputs across temperatures side-by-side in JSON + Markdown.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer

EXP02_DIR = Path(__file__).resolve().parents[1]
EXP01_SRC = EXP02_DIR.parent / "01_exp-ko-wiki-tf" / "src"
if str(EXP01_SRC) not in sys.path:
    sys.path.insert(0, str(EXP01_SRC))

from build_tokenizer import sha256_file  # noqa: E402
from eval_prompts import ngram_repetition_rate  # noqa: E402
from generate import generate_tokens  # noqa: E402
from model_tf import ModernGPT, TransformerConfig  # noqa: E402
from presets import SHARED_TOKENIZER_PATH  # noqa: E402
from train import resolve_device  # noqa: E402

# 10 representative prompts taken verbatim from Part 2's 20-prompt suite
SWEEP_PROMPTS: list[str] = [
    "서울은",
    "대한민국의 수도는",
    "부산은",
    "한국의 역사는",
    "조선 시대에는",
    "이 도시는",
    "이 학교는",
    "이 영화는",
    "과학 기술은",
    "2037년에는",
]

DEFAULT_TEMPERATURES: list[float] = [0.0, 0.3, 0.7, 1.0, 1.3]


def distinct_n(tokens: list[int], n: int = 2) -> float:
    """Ratio of unique n-grams to total n-grams (higher = more diverse)."""
    if len(tokens) < n:
        return 1.0 if tokens else 0.0
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(ngrams)) / len(ngrams)


def run_temperature_sweep(
    checkpoint_path: Path | str,
    *,
    model_label: str = "model",
    tokenizer_path: Path | str = SHARED_TOKENIZER_PATH,
    prompts: list[str] = SWEEP_PROMPTS,
    temperatures: list[float] = DEFAULT_TEMPERATURES,
    seeds_per_prompt: int = 2,
    max_new_tokens: int = 120,
    top_k: int = 50,
    base_seed: int = 100,
    device_arg: str = "auto",
) -> dict[str, Any]:
    ckpt_path = Path(checkpoint_path)
    device = resolve_device(device_arg)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = TransformerConfig(**ckpt["config"])
    model = ModernGPT(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    ckpt_sha = sha256_file(ckpt_path)
    ckpt_step = int(ckpt.get("step", -1))
    param_counts = model.parameter_breakdown()

    per_temp_summary: list[dict[str, Any]] = []
    all_samples: list[dict[str, Any]] = []

    for temp in temperatures:
        # Greedy (T=0.0) is deterministic so 1 run per prompt suffices; stochastic T runs seeds_per_prompt
        n_seeds = 1 if temp <= 0.0 else seeds_per_prompt
        eos_hits = 0
        len_sum = 0
        rep4_sum = 0.0
        dist2_sum = 0.0
        count = 0

        for p_idx, prompt in enumerate(prompts):
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
            for s_idx in range(n_seeds):
                seed = base_seed + p_idx * 100 + s_idx
                full_ids = generate_tokens(
                    model,
                    prompt_ids,
                    max_new_tokens=max_new_tokens,
                    temperature=temp,
                    top_k=top_k,
                    seed=seed,
                    device=device,
                )
                gen_ids = full_ids[len(prompt_ids) :]
                hit_eos = len(gen_ids) < max_new_tokens
                rep4 = ngram_repetition_rate(gen_ids, n=4)
                dist2 = distinct_n(gen_ids, n=2)
                text = tokenizer.decode(full_ids, skip_special_tokens=True)

                eos_hits += int(hit_eos)
                len_sum += len(gen_ids)
                rep4_sum += rep4
                dist2_sum += dist2
                count += 1

                all_samples.append(
                    {
                        "model_label": model_label,
                        "temperature": temp,
                        "prompt_index": p_idx,
                        "prompt": prompt,
                        "seed": seed,
                        "generated_tokens": len(gen_ids),
                        "stopped_by_eos": hit_eos,
                        "rep4_rate": round(rep4, 4),
                        "distinct2": round(dist2, 4),
                        "text": text,
                    }
                )

        denom = max(count, 1)
        summary_row = {
            "temperature": temp,
            "num_samples": count,
            "eos_stop_rate": round(eos_hits / denom, 4),
            "avg_generated_tokens": round(len_sum / denom, 2),
            "avg_rep4_rate": round(rep4_sum / denom, 4),
            "avg_distinct2": round(dist2_sum / denom, 4),
        }
        per_temp_summary.append(summary_row)
        print(
            f"[TEMP T={temp:.1f}] samples={count:2d} | eos={summary_row['eos_stop_rate']*100:5.1f}% | "
            f"avg_tok={summary_row['avg_generated_tokens']:5.1f} | "
            f"rep4={summary_row['avg_rep4_rate']*100:5.2f}% | "
            f"distinct2={summary_row['avg_distinct2']*100:5.1f}%"
        )

    return {
        "meta": {
            "model_label": model_label,
            "checkpoint": str(ckpt_path),
            "checkpoint_sha256": ckpt_sha,
            "checkpoint_step": ckpt_step,
            "total_params": param_counts["total"],
            "non_embedding_params": param_counts["non_embedding"],
            "device": str(device),
            "top_k": top_k,
            "max_new_tokens": max_new_tokens,
            "temperatures": temperatures,
            "num_prompts": len(prompts),
            "seeds_per_prompt": seeds_per_prompt,
        },
        "summary": per_temp_summary,
        "samples": all_samples,
    }


def write_sweep_outputs(result: dict[str, Any], out_dir: Path, prefix: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{prefix}.json"
    md_path = out_dir / f"{prefix}.md"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    m = result["meta"]
    lines = [
        f"# Temperature Sweep — {m['model_label']} ({m['total_params']/1e6:.2f}M, step {m['checkpoint_step']:,})",
        "",
        f"- Checkpoint: `{m['checkpoint']}`",
        f"- Device: `{m['device']}` | `top_k={m['top_k']}` | `max_new_tokens={m['max_new_tokens']}`",
        "",
        "## 온도별 정량 요약",
        "",
        "| Temperature | 샘플 수 | EOS 종료율 | 평균 생성 토큰 | 4-gram 반복률 (낮을수록 덜 반복) | Distinct-2 다양성 (높을수록 다양) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["summary"]:
        t_lbl = "0.0 (greedy)" if row["temperature"] == 0.0 else f"{row['temperature']:.1f}"
        lines.append(
            f"| `{t_lbl}` | {row['num_samples']} | {row['eos_stop_rate']*100:.1f}% | "
            f"{row['avg_generated_tokens']:.1f} | {row['avg_rep4_rate']*100:.2f}% | "
            f"{row['avg_distinct2']*100:.1f}% |"
        )

    lines.extend(["", "## 프롬프트별 온도 비교 (첫 번째 시드 기준)", ""])
    # Group first sample per (prompt, temp)
    seen_prompts: list[str] = []
    by_prompt: dict[str, list[dict[str, Any]]] = {}
    for rec in result["samples"]:
        p = rec["prompt"]
        if p not in by_prompt:
            seen_prompts.append(p)
            by_prompt[p] = []
        # keep only the first seed for each temperature in Markdown overview
        if not any(x["temperature"] == rec["temperature"] for x in by_prompt[p]):
            by_prompt[p].append(rec)

    for idx, p in enumerate(seen_prompts, 1):
        lines.append(f"### {idx}. `{p}`")
        lines.append("")
        for rec in by_prompt[p]:
            t_lbl = "0.0 (greedy)" if rec["temperature"] == 0.0 else f"{rec['temperature']:.1f}"
            lines.append(
                f"- **T={t_lbl}** (tok={rec['generated_tokens']}, eos={rec['stopped_by_eos']}, "
                f"rep4={rec['rep4_rate']*100:.1f}%): {rec['text']}"
            )
        lines.append("")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path


def main() -> None:
    p = argparse.ArgumentParser(description="Run Temperature Sweep on a ModernGPT checkpoint.")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--label", type=str, default="medium_33.8M")
    p.add_argument("--tokenizer", type=Path, default=SHARED_TOKENIZER_PATH)
    p.add_argument(
        "--temps",
        type=float,
        nargs="+",
        default=DEFAULT_TEMPERATURES,
    )
    p.add_argument("--seeds-per-prompt", type=int, default=2)
    p.add_argument("--max-new-tokens", type=int, default=120)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--seed", type=int, default=100)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--out-dir", type=Path, default=EXP02_DIR / "reports")
    p.add_argument("--prefix", type=str, default="temp_sweep_medium")
    args = p.parse_args()

    res = run_temperature_sweep(
        args.checkpoint,
        model_label=args.label,
        tokenizer_path=args.tokenizer,
        temperatures=args.temps,
        seeds_per_prompt=args.seeds_per_prompt,
        max_new_tokens=args.max_new_tokens,
        top_k=args.top_k,
        base_seed=args.seed,
        device_arg=args.device,
    )
    jp, mp = write_sweep_outputs(res, args.out_dir, args.prefix)
    print(f"[TEMP SWEEP] Saved -> {jp} & {mp}")


if __name__ == "__main__":
    main()
