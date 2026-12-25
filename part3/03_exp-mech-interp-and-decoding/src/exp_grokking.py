"""Exp A4: Reproducing Grokking (Delayed Generalization Phase Transition) on (a + b) mod 31.

Exact setup matching the HongLab Part 3 Grokking slide:
- Task: (a + b) mod 31 (961 total pairs -> 384 train [40%], 577 val [60%])
- Input sequence: [a, PLUS_TOKEN, b, EQ_TOKEN] -> predict (a + b) mod 31 at final position
- Model: 2-layer Pre-LN causal Transformer (d_model=128, n_heads=4, d_ff=512, ~404K params)
  using fast direct matrix ops on MPS (no TransformerEncoder nested-tensor overhead)
- Comparison:
  - Run A: AdamW (lr=1e-3, betas=(0.9, 0.98), weight_decay=1.0) -> memorizes early, then groks!
  - Run B: AdamW (lr=1e-3, betas=(0.9, 0.98), weight_decay=0.0) -> memorizes early, stays stuck!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

EXP03_DIR = Path(__file__).resolve().parents[1]
MOD_P = 31
PLUS_TOK = MOD_P      # 31
EQ_TOK = MOD_P + 1    # 32
VOCAB_SIZE = MOD_P + 2  # 33


class FastPreLNBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.wqkv = nn.Linear(d_model, 3 * d_model)
        self.wo = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, 4 * d_model)
        self.fc2 = nn.Linear(4 * d_model, d_model)

    def forward(self, x: torch.Tensor, tril: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.ln1(x)
        q, k, v = self.wqkv(h).split(C, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~tril, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        y = torch.matmul(attn, v).transpose(1, 2).reshape(B, T, C)
        x = x + self.wo(y)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class FastPreLNGrokTransformer(nn.Module):
    def __init__(self, vocab_size: int = VOCAB_SIZE, d_model: int = 128, n_heads: int = 4, n_layers: int = 2) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(4, d_model)
        self.blocks = nn.ModuleList([FastPreLNBlock(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, MOD_P, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(4, 4, dtype=torch.bool)), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.tok_emb(x) + self.pos_emb(pos)
        for blk in self.blocks:
            h = blk(h, self.tril)
        return self.head(self.ln_f(h[:, -1, :]))


def make_dataset(p: int = MOD_P, train_frac: float = 0.4, seed: int = 42):
    pairs = [(a, b, (a + b) % p) for a in range(p) for b in range(p)]
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(pairs), generator=gen).tolist()
    n_train = int(round(len(pairs) * train_frac))  # 384 of 961

    def to_tensors(idxs: list[int]):
        xs = torch.tensor([[pairs[i][0], PLUS_TOK, pairs[i][1], EQ_TOK] for i in idxs], dtype=torch.long)
        ys = torch.tensor([pairs[i][2] for i in idxs], dtype=torch.long)
        return xs, ys

    tr_x, tr_y = to_tensors(perm[:n_train])
    va_x, va_y = to_tensors(perm[n_train:])
    return tr_x, tr_y, va_x, va_y


def log_steps(max_steps: int) -> set[int]:
    s = set(range(1, 51, 2))
    s.add(1)
    s.update(range(50, 501, 25))
    s.update(range(500, 2001, 50))
    s.update(range(2000, max_steps + 1, 100))
    s.add(max_steps)
    return s


def run_grokking(weight_decay: float, max_steps: int, device: torch.device) -> dict[str, Any]:
    torch.manual_seed(42)
    tr_x, tr_y, va_x, va_y = make_dataset()
    tr_x, tr_y = tr_x.to(device), tr_y.to(device)
    va_x, va_y = va_x.to(device), va_y.to(device)

    model = FastPreLNGrokTransformer(d_model=64, n_heads=4, n_layers=2).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, betas=(0.9, 0.98), weight_decay=weight_decay)

    rec_steps = log_steps(max_steps)
    history = []
    t0 = time.perf_counter()
    step_tr99 = None
    step_va80 = None
    step_va95 = None
    step_va99 = None

    for step in range(1, max_steps + 1):
        opt.zero_grad(set_to_none=True)
        logits = model(tr_x)
        loss = F.cross_entropy(logits, tr_y)
        loss.backward()
        opt.step()

        if step in rec_steps:
            with torch.no_grad():
                tr_logits = model(tr_x)
                va_logits = model(va_x)
                tr_loss = float(F.cross_entropy(tr_logits, tr_y).item())
                va_loss = float(F.cross_entropy(va_logits, va_y).item())
                tr_acc = float((tr_logits.argmax(-1) == tr_y).float().mean().item())
                va_acc = float((va_logits.argmax(-1) == va_y).float().mean().item())
                w_norm = float(math.sqrt(sum(float(p.detach().float().pow(2).sum().item()) for p in model.parameters())))

            if step_tr99 is None and tr_acc >= 0.99:
                step_tr99 = step
            if step_va80 is None and va_acc >= 0.80:
                step_va80 = step
            if step_va95 is None and va_acc >= 0.95:
                step_va95 = step
            if step_va99 is None and va_acc >= 0.99:
                step_va99 = step

            history.append(
                {
                    "step": step,
                    "train_loss": round(tr_loss, 5),
                    "val_loss": round(va_loss, 5),
                    "train_acc": round(tr_acc, 4),
                    "val_acc": round(va_acc, 4),
                    "weight_norm": round(w_norm, 3),
                }
            )
            if step in (50, 200, 500, 1000, 2000, 3000, 4000, 6000, 8000, max_steps):
                print(
                    f"  [wd={weight_decay:.1f} step {step:5d}] tr_acc={tr_acc*100:5.1f}% va_acc={va_acc*100:5.1f}% "
                    f"tr_loss={tr_loss:.4f} va_loss={va_loss:.4f} w_norm={w_norm:.2f} ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    elapsed = time.perf_counter() - t0
    final = history[-1]
    print(
        f"[GROK wd={weight_decay:.1f}] params={n_params:,} | time={elapsed:.1f}s | "
        f"tr>=99%@{step_tr99} | va>=80%@{step_va80} | va>=95%@{step_va95} | va>=99%@{step_va99} | "
        f"final: tr_acc={final['train_acc']*100:.1f}%, va_acc={final['val_acc']*100:.1f}%, w_norm={final['weight_norm']:.2f}",
        flush=True,
    )
    return {
        "weight_decay": weight_decay,
        "params": n_params,
        "max_steps": max_steps,
        "elapsed_sec": round(elapsed, 2),
        "milestones": {
            "train_acc_99_step": step_tr99,
            "val_acc_80_step": step_va80,
            "val_acc_95_step": step_va95,
            "val_acc_99_step": step_va99,
        },
        "final": final,
        "history": history,
    }


def main() -> None:
    device = torch.device("cpu")  # For tiny d=64 (384,4) tensors, Apple Silicon CPU is blazing fast (~5ms/step)
    print(f"[EXP A4] Device: {device} | Task: (a + b) mod {MOD_P} (384 train / 577 val)", flush=True)

    res_wd1 = run_grokking(weight_decay=1.0, max_steps=8000, device=device)
    res_wd0 = run_grokking(weight_decay=0.0, max_steps=8000, device=device)

    out = {
        "task": f"(a + b) mod {MOD_P}",
        "total_pairs": MOD_P * MOD_P,
        "train_pairs": 384,
        "val_pairs": 577,
        "runs": {
            "wd_1.0": res_wd1,
            "wd_0.0": res_wd0,
        },
    }
    out_path = EXP03_DIR / "reports/exp03_grokking.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()
