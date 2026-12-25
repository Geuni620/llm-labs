"""Exp A3: Rescuing Low-Temperature Repetition Collapse with repetition_penalty & top_p.

Tests Large (90.38M) and Medium (33.83M) on the exact 10 SWEEP_PROMPTS from Exp 02
across 6 controlled decoding recipes:
  1. T=0.3, top_k=50, rep_penalty=1.00  (baseline low-T collapse)
  2. T=0.3, top_k=50, rep_penalty=1.10
  3. T=0.3, top_k=50, rep_penalty=1.20
  4. T=0.3, top_k=50, rep_penalty=1.35
  5. T=0.7, top_p=0.90, rep_penalty=1.00 (Nucleus)
  6. T=0.7, top_p=0.90, rep_penalty=1.10 (Nucleus + gentle rep penalty)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

EXP03_DIR = Path(__file__).resolve().parents[1]
PART3_DIR = EXP03_DIR.parent
EXP01_SRC = PART3_DIR / "01_exp-ko-wiki-tf" / "src"
EXP02_SRC = PART3_DIR / "02_exp-scaling-and-temp" / "src"
for p in (EXP01_SRC, EXP02_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from data import BOS_ID, EOS_ID  # noqa: E402
from eval_prompts import ngram_repetition_rate  # noqa: E402
from model_tf import ModernGPT, TransformerConfig  # noqa: E402
from temp_sweep import SWEEP_PROMPTS, distinct_n  # noqa: E402
from train import resolve_device  # noqa: E402

TOKENIZER_PATH = PART3_DIR / "01_exp-ko-wiki-tf/tokenizer/ko_wiki_bpe_32768.json"
CHECKPOINTS = {
    "medium": PART3_DIR / "01_exp-ko-wiki-tf/checkpoints/tf_exp01/best.pt",
    "large": PART3_DIR / "02_exp-scaling-and-temp/checkpoints/tf_exp02_large/best.pt",
}

RECIPES = [
    {"name": "T0.3_topK50_rep1.00", "temperature": 0.3, "top_k": 50, "top_p": 1.0, "rep_penalty": 1.00},
    {"name": "T0.3_topK50_rep1.10", "temperature": 0.3, "top_k": 50, "top_p": 1.0, "rep_penalty": 1.10},
    {"name": "T0.3_topK50_rep1.20", "temperature": 0.3, "top_k": 50, "top_p": 1.0, "rep_penalty": 1.20},
    {"name": "T0.3_topK50_rep1.35", "temperature": 0.3, "top_k": 50, "top_p": 1.0, "rep_penalty": 1.35},
    {"name": "T0.7_topP0.90_rep1.00", "temperature": 0.7, "top_k": 0, "top_p": 0.90, "rep_penalty": 1.00},
    {"name": "T0.7_topP0.90_rep1.10", "temperature": 0.7, "top_k": 0, "top_p": 0.90, "rep_penalty": 1.10},
]


@torch.no_grad()
def generate_with_controls(
    model: ModernGPT,
    prompt_ids: list[int],
    *,
    max_new_tokens: int = 120,
    temperature: float = 0.3,
    top_k: int = 50,
    top_p: float = 1.0,
    rep_penalty: float = 1.0,
    seed: int = 100,
    device: torch.device,
) -> tuple[list[int], bool]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    ids = list(prompt_ids)
    generated: list[int] = []
    stopped_by_eos = False

    for _ in range(max_new_tokens):
        ctx = ids[-model.cfg.block_size :]
        x = torch.tensor([ctx], dtype=torch.long, device=device)
        logits, _ = model(x, targets=None)
        next_logits = logits[0, -1, :].float().cpu()

        # Keskar et al. (CTRL) repetition penalty on already-seen tokens
        if rep_penalty != 1.0:
            seen = torch.tensor(list(set(ids)), dtype=torch.long)
            vals = next_logits[seen]
            next_logits[seen] = torch.where(vals > 0, vals / rep_penalty, vals * rep_penalty)

        if temperature <= 0.0:
            next_id = int(torch.argmax(next_logits).item())
        else:
            scaled = next_logits / temperature
            if top_k > 0 and top_k < scaled.size(-1):
                v, _ = torch.topk(scaled, top_k)
                scaled[scaled < v[-1]] = float("-inf")
            if 0.0 < top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
                cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                remove = cum_probs > top_p
                remove[1:] = remove[:-1].clone()
                remove[0] = False
                scaled[sorted_idx[remove]] = float("-inf")
            probs = F.softmax(scaled, dim=-1)
            next_id = int(torch.multinomial(probs, num_samples=1, generator=gen).item())

        if next_id == EOS_ID:
            stopped_by_eos = True
            break
        ids.append(next_id)
        generated.append(next_id)

    return generated, stopped_by_eos


def main() -> None:
    device = resolve_device("auto")
    print(f"[EXP A3] Device: {device}")
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))

    all_results: dict[str, Any] = {"prompts": SWEEP_PROMPTS, "recipes": RECIPES, "models": {}}

    for model_name, ckpt_path in CHECKPOINTS.items():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = TransformerConfig(**ckpt["config"])
        model = ModernGPT(cfg).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()

        print(f"\n=== {model_name.upper()} ===")
        summaries = []
        samples = []
        for rec in RECIPES:
            eos_hits = 0
            tok_lens = []
            rep4s = []
            d2s = []
            for p_idx, prompt in enumerate(SWEEP_PROMPTS):
                prompt_ids = [BOS_ID] + tok.encode(prompt).ids
                for s_idx in range(2):
                    seed = 100 + p_idx * 10 + s_idx
                    gen_ids, stopped = generate_with_controls(
                        model,
                        prompt_ids,
                        max_new_tokens=120,
                        temperature=rec["temperature"],
                        top_k=rec["top_k"],
                        top_p=rec["top_p"],
                        rep_penalty=rec["rep_penalty"],
                        seed=seed,
                        device=device,
                    )
                    r4 = ngram_repetition_rate(gen_ids, n=4)
                    d2 = distinct_n(gen_ids, n=2)
                    eos_hits += int(stopped)
                    tok_lens.append(len(gen_ids))
                    rep4s.append(r4)
                    d2s.append(d2)
                    if s_idx == 0 and p_idx in (1, 4, 8):  # save key representative texts
                        samples.append(
                            {
                                "recipe": rec["name"],
                                "prompt": prompt,
                                "stopped_by_eos": stopped,
                                "tokens": len(gen_ids),
                                "rep4": round(r4, 4),
                                "distinct2": round(d2, 4),
                                "text": tok.decode(prompt_ids[1:] + gen_ids),
                            }
                        )
            n = len(tok_lens)
            row = {
                "recipe": rec["name"],
                "temperature": rec["temperature"],
                "top_k": rec["top_k"],
                "top_p": rec["top_p"],
                "rep_penalty": rec["rep_penalty"],
                "eos_stop_rate": round(eos_hits / n, 4),
                "avg_tokens": round(sum(tok_lens) / n, 2),
                "avg_rep4": round(sum(rep4s) / n, 4),
                "avg_distinct2": round(sum(d2s) / n, 4),
            }
            summaries.append(row)
            print(
                f"  {rec['name']:22s} | eos={row['eos_stop_rate']*100:5.1f}% | "
                f"tok={row['avg_tokens']:5.1f} | rep4={row['avg_rep4']*100:5.2f}% | dist2={row['avg_distinct2']*100:5.1f}%"
            )

        all_results["models"][model_name] = {"summary": summaries, "samples": samples}
        del model
        if device.type == "mps":
            torch.mps.empty_cache()

    out_path = EXP03_DIR / "reports/exp03_decoding_rescue.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_path}")


if __name__ == "__main__":
    main()
