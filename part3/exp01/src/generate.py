"""Text generation script for ModernGPT (prompt continuation & unconditional sampling).

Uses the inference-optimized `lm_head` path (`model(idx)` returns `(B, 1, vocab_size)`
for the last token only) with deterministic seeding, temperature, and top-k filtering.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from data import BOS_ID, EOS_ID, PAD_ID, UNK_ID
from encode import DEFAULT_TOKENIZER_PATH
from model_tf import ModernGPT, TransformerConfig
from train import resolve_device


@torch.no_grad()
def generate_tokens(
    model: ModernGPT,
    prompt_ids: list[int],
    max_new_tokens: int = 128,
    temperature: float = 0.8,
    top_k: int = 50,
    seed: int = 0,
    device: torch.device | None = None,
) -> list[int]:
    """Autoregressively sample token IDs until `<eos>` or `max_new_tokens`."""
    model.eval()
    if device is None:
        device = next(model.parameters()).device

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    if not prompt_ids or prompt_ids[0] != BOS_ID:
        seq = [BOS_ID, *prompt_ids]
    else:
        seq = list(prompt_ids)

    idx = torch.tensor([seq], dtype=torch.long, device=device)
    block_size = model.cfg.block_size
    forbidden = [PAD_ID, UNK_ID, BOS_ID]

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]
        # Default inference call projects only the last token through lm_head -> (1, 1, V)
        logits, _ = model(idx_cond)
        next_logits = logits[0, -1, :].float()

        # Suppress non-terminating control tokens during sampling
        for fid in forbidden:
            if 0 <= fid < next_logits.numel():
                next_logits[fid] = float("-inf")

        if temperature <= 0.0:
            next_id = int(torch.argmax(next_logits).item())
        else:
            next_logits = next_logits / temperature
            if top_k > 0 and top_k < next_logits.numel():
                top_vals, _ = torch.topk(next_logits, top_k)
                cutoff = top_vals[-1]
                next_logits = next_logits.masked_fill(next_logits < cutoff, float("-inf"))
            probs = F.softmax(next_logits, dim=-1)
            next_id = int(torch.multinomial(probs, num_samples=1, generator=gen).item())

        if next_id == EOS_ID:
            break
        idx = torch.cat(
            [idx, torch.tensor([[next_id]], dtype=torch.long, device=device)], dim=1
        )

    # Strip leading <bos>
    return idx[0, 1:].tolist()


def generate_text(
    checkpoint_path: Path | str,
    tokenizer_path: Path | str = DEFAULT_TOKENIZER_PATH,
    prompt: str = "",
    max_new_tokens: int = 128,
    temperature: float = 0.8,
    top_k: int = 50,
    seed: int = 0,
    device_arg: str = "auto",
) -> tuple[str, list[int]]:
    device = resolve_device(device_arg)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    ckpt = torch.load(Path(checkpoint_path), map_location=device, weights_only=False)
    cfg = TransformerConfig(**ckpt["config"])
    model = ModernGPT(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    prompt_ids = tokenizer.encode(prompt).ids if prompt else []
    out_ids = generate_tokens(
        model,
        prompt_ids=prompt_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        seed=seed,
        device=device,
    )
    text = tokenizer.decode(out_ids, skip_special_tokens=True)
    return text, out_ids


def main() -> None:
    p = argparse.ArgumentParser(description="Generate text from a trained ModernGPT checkpoint.")
    p.add_argument("checkpoint", type=Path, help="Path to best.pt or last.pt.")
    p.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER_PATH)
    p.add_argument("--prompt", type=str, default="", help="Empty string = unconditional generation.")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--num-samples", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    args = p.parse_args()

    for i in range(args.num_samples):
        text, ids = generate_text(
            args.checkpoint,
            tokenizer_path=args.tokenizer,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            seed=args.seed + i,
            device_arg=args.device,
        )
        print(f"--- Sample #{i + 1} (seed={args.seed + i}, tokens={len(ids)}) ---")
        print(text)


if __name__ == "__main__":
    main()
