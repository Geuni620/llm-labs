"""Exp A1: Induction Head & In-Context Learning (ICL) Analysis on Tiny/Medium/Large.

Measures:
1. Quantitative repeated random-token sequence copying (Olsson et al., 2022):
   - Input: [BOS, x_0..x_{L-1}, x_0..x_{L-1}] (L=32, 64 random sequences)
   - In-context CE drop (1st half vs 2nd half) & exact top-1 copy accuracy
   - Exact per-(layer, head) Induction Score & Previous-Token Head Score
2. Natural & counterfactual Korean ICL copying prompts:
   - Tests whether the model copies novel bindings from context rather than pretraining memory
   - Captures the exact (T, T) attention matrix of Large's strongest induction head
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

EXP03_DIR = Path(__file__).resolve().parents[1]
PART3_DIR = EXP03_DIR.parent
EXP01_SRC = PART3_DIR / "01_exp-ko-wiki-tf" / "src"
if str(EXP01_SRC) not in sys.path:
    sys.path.insert(0, str(EXP01_SRC))

from data import BOS_ID  # noqa: E402
from model_tf import ModernGPT, TransformerConfig, apply_rope  # noqa: E402
from train import resolve_device  # noqa: E402

TOKENIZER_PATH = PART3_DIR / "01_exp-ko-wiki-tf/tokenizer/ko_wiki_bpe_32768.json"
CHECKPOINTS = {
    "tiny": PART3_DIR / "02_exp-scaling-and-temp/checkpoints/tf_exp02_tiny/best.pt",
    "medium": PART3_DIR / "01_exp-ko-wiki-tf/checkpoints/tf_exp01/best.pt",
    "large": PART3_DIR / "02_exp-scaling-and-temp/checkpoints/tf_exp02_large/best.pt",
}

KOREAN_ICL_PROMPTS = [
    {
        "id": "natural_fruits",
        "kind": "natural_pattern",
        "prompt": "철수는 사과를 좋아한다. 영희는 배를 좋아한다. 민수는 포도를 좋아한다. 철수는",
        "expected_sub": "사과",
    },
    {
        "id": "natural_capitals",
        "kind": "natural_pattern",
        "prompt": "한국의 수도는 서울이다. 일본의 수도는 도쿄이다. 프랑스의 수도는 파리이다. 한국의 수도는",
        "expected_sub": "서울",
    },
    {
        "id": "counterfactual_capital",
        "kind": "counterfactual",
        "prompt": "한국의 수도는 부산이다. 일본의 수도는 오사카이다. 프랑스의 수도는 리옹이다. 한국의 수도는",
        "expected_sub": "부산",
    },
    {
        "id": "novel_binding",
        "kind": "counterfactual",
        "prompt": "알파 팀의 점수는 73점이다. 베타 팀의 점수는 41점이다. 감마 팀의 점수는 89점이다. 알파 팀의 점수는",
        "expected_sub": "73",
    },
]


def load_model(ckpt_path: Path, device: torch.device) -> tuple[ModernGPT, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = TransformerConfig(**ckpt["config"])
    model = ModernGPT(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def forward_with_attentions(
    model: ModernGPT,
    idx: torch.Tensor,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Exact ModernGPT forward pass returning (logits, [attn_l0, ..., attn_l{L-1}]).

    Each attn tensor has shape (B, H, T, T) in float32.
    """
    B, T = idx.shape
    x = model.tok_emb(idx)
    cos = model.rope_cos[:, :, :T, :]
    sin = model.rope_sin[:, :, :T, :]
    causal_mask = torch.tril(torch.ones((T, T), dtype=torch.bool, device=idx.device))

    all_attns: list[torch.Tensor] = []
    for blk in model.blocks:
        h = blk.norm1(x)
        C = h.size(-1)
        attn_mod = blk.attn
        q, k, v = attn_mod.wqkv(h).split(C, dim=-1)
        q = q.view(B, T, attn_mod.n_heads, attn_mod.head_dim).transpose(1, 2)
        k = k.view(B, T, attn_mod.n_heads, attn_mod.head_dim).transpose(1, 2)
        v = v.view(B, T, attn_mod.n_heads, attn_mod.head_dim).transpose(1, 2)

        q = apply_rope(attn_mod.q_norm(q), cos, sin)
        k = apply_rope(attn_mod.k_norm(k), cos, sin)

        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(attn_mod.head_dim)
        scores = scores.masked_fill(~causal_mask, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        all_attns.append(weights.detach().cpu())

        y = torch.matmul(weights.to(v.dtype), v)
        y = y.transpose(1, 2).reshape(B, T, C)
        x = x + attn_mod.wo(y)
        x = x + blk.ffn(blk.norm2(x))

    x = model.final_norm(x)
    logits = model.lm_head(x)
    return logits, all_attns


def evaluate_model(name: str, ckpt_path: Path, tok: Tokenizer, device: torch.device) -> dict[str, Any]:
    model, ckpt = load_model(ckpt_path, device)
    cfg = model.cfg

    # 0. Sanity-check mathematical equivalence with ModernGPT.forward
    check_idx = torch.tensor([[BOS_ID, 120, 450, 999, 120, 450]], dtype=torch.long, device=device)
    logits_custom, _ = forward_with_attentions(model, check_idx)
    with torch.no_grad():
        logits_ref, _ = model(check_idx, targets=None, return_all_logits=True)
    max_diff = float((logits_custom.float() - logits_ref.float()).abs().max().item())
    assert max_diff < 1e-3, f"Forward mismatch for {name}: max_diff={max_diff}"

    # 1. Repeated random token sequence test (Olsson et al., 2022)
    gen = torch.Generator().manual_seed(2026)
    N_SEQ = 64
    HALF_LEN = 32
    rand_seq = torch.randint(100, cfg.vocab_size, (N_SEQ, HALF_LEN), generator=gen)
    bos_col = torch.full((N_SEQ, 1), BOS_ID, dtype=torch.long)
    full_seq = torch.cat([bos_col, rand_seq, rand_seq], dim=1)  # (64, 65)

    # Run in batches of 16 for low memory
    n_layers, n_heads = cfg.n_layers, cfg.n_heads
    ind_sum = torch.zeros((n_layers, n_heads), dtype=torch.float64)
    prev_sum = torch.zeros((n_layers, n_heads), dtype=torch.float64)
    half1_ce_sum = 0.0
    half2_ce_sum = 0.0
    half1_correct = 0
    half2_correct = 0
    count_tokens = 0
    # Per-offset copy accuracy across 2nd half (k=0..HALF_LEN-2)
    k_correct = torch.zeros(HALF_LEN - 1, dtype=torch.long)
    k_loss_sum = torch.zeros(HALF_LEN - 1, dtype=torch.float64)

    for start in range(0, N_SEQ, 16):
        batch = full_seq[start : start + 16].to(device)
        B = batch.size(0)
        logits, attns = forward_with_attentions(model, batch)
        logits_f = logits.float().cpu()
        batch_cpu = batch.cpu()

        # Predict token t+1 from position t
        # 1st half: positions 1..HALF_LEN-1 predicting 2..HALF_LEN (31 predictions)
        # 2nd half: positions 1+HALF_LEN..2*HALF_LEN-1 predicting 2+HALF_LEN..2*HALF_LEN (31 predictions)
        l1 = logits_f[:, 1:HALF_LEN, :]
        t1 = batch_cpu[:, 2 : HALF_LEN + 1]
        l2 = logits_f[:, 1 + HALF_LEN : 2 * HALF_LEN, :]
        t2 = batch_cpu[:, 2 + HALF_LEN : 2 * HALF_LEN + 1]

        ce1 = F.cross_entropy(l1.reshape(-1, cfg.vocab_size), t1.reshape(-1), reduction="sum").item()
        ce2_tok = F.cross_entropy(
            l2.reshape(-1, cfg.vocab_size), t2.reshape(-1), reduction="none"
        ).view(B, HALF_LEN - 1)
        half1_ce_sum += ce1
        half2_ce_sum += float(ce2_tok.sum().item())
        k_loss_sum += ce2_tok.sum(dim=0).double()

        p1 = l1.argmax(dim=-1)
        p2 = l2.argmax(dim=-1)
        half1_correct += int((p1 == t1).sum().item())
        half2_correct += int((p2 == t2).sum().item())
        k_correct += (p2 == t2).sum(dim=0)
        count_tokens += B * (HALF_LEN - 1)

        # Exact Induction Score: query i = 1 + HALF_LEN + k attends to key j = 1 + k + 1 = 2 + k
        q_idx = torch.arange(1 + HALF_LEN, 2 * HALF_LEN)      # length 31 (k=0..30)
        k_idx = torch.arange(2, HALF_LEN + 1)                 # length 31 (2+k)
        # Prev-token score: query t attends to key t-1 (t=1..T-1)
        T = batch.size(1)
        p_q = torch.arange(1, T)
        p_k = torch.arange(0, T - 1)

        for l_idx, a in enumerate(attns):
            # a: (B, H, T, T)
            ind_vals = a[:, :, q_idx, k_idx]  # (B, H, 31)
            ind_sum[l_idx] += ind_vals.mean(dim=-1).sum(dim=0).double()
            prev_vals = a[:, :, p_q, p_k]     # (B, H, T-1)
            prev_sum[l_idx] += prev_vals.mean(dim=-1).sum(dim=0).double()

    ind_matrix = (ind_sum / N_SEQ).tolist()
    prev_matrix = (prev_sum / N_SEQ).tolist()

    # Find top 5 induction heads & top 3 prev-token heads
    ind_heads = sorted(
        [
            {"layer": l, "head": h, "score": round(ind_matrix[l][h], 4)}
            for l in range(n_layers)
            for h in range(n_heads)
        ],
        key=lambda d: d["score"],
        reverse=True,
    )
    prev_heads = sorted(
        [
            {"layer": l, "head": h, "score": round(prev_matrix[l][h], 4)}
            for l in range(n_layers)
            for h in range(n_heads)
        ],
        key=lambda d: d["score"],
        reverse=True,
    )

    # 2. Korean ICL prompts
    korean_results = []
    sample_heatmap = None
    best_l = ind_heads[0]["layer"]
    best_h = ind_heads[0]["head"]

    for item in KOREAN_ICL_PROMPTS:
        enc = tok.encode(item["prompt"])
        ids = [BOS_ID] + enc.ids
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        logits, attns = forward_with_attentions(model, inp)
        probs = F.softmax(logits[0, -1, :].float().cpu(), dim=-1)
        top_probs, top_ids = torch.topk(probs, k=5)

        expected_ids = tok.encode(" " + item["expected_sub"]).ids
        expected_ids_nospace = tok.encode(item["expected_sub"]).ids
        cand_ids = list(dict.fromkeys(expected_ids[:1] + expected_ids_nospace[:1]))
        expected_prob = float(sum(probs[tid].item() for tid in cand_ids))
        top5 = [
            {
                "token_id": int(tid),
                "token": tok.decode([int(tid)]),
                "prob": round(float(p), 4),
            }
            for p, tid in zip(top_probs.tolist(), top_ids.tolist())
        ]
        korean_results.append(
            {
                "id": item["id"],
                "kind": item["kind"],
                "prompt": item["prompt"],
                "expected_sub": item["expected_sub"],
                "expected_first_tok_prob": round(expected_prob, 4),
                "top5": top5,
            }
        )

        if item["id"] == "natural_fruits":
            tok_labels = ["<bos>"] + [tok.decode([tid]) for tid in enc.ids]
            sample_heatmap = {
                "prompt_id": item["id"],
                "layer": best_l,
                "head": best_h,
                "induction_score": ind_heads[0]["score"],
                "tokens": tok_labels,
                "matrix": [[round(float(v), 4) for v in row] for row in attns[best_l][0, best_h].tolist()],
            }

    half1_ce = half1_ce_sum / count_tokens
    half2_ce = half2_ce_sum / count_tokens
    res = {
        "model": name,
        "checkpoint_step": ckpt.get("step"),
        "n_layers": n_layers,
        "n_heads": n_heads,
        "forward_equiv_max_diff": round(max_diff, 6),
        "random_copy": {
            "num_sequences": N_SEQ,
            "half_len": HALF_LEN,
            "half1_ce": round(half1_ce, 4),
            "half2_ce": round(half2_ce, 4),
            "icl_ce_drop": round(half1_ce - half2_ce, 4),
            "half1_acc": round(half1_correct / count_tokens, 4),
            "half2_acc": round(half2_correct / count_tokens, 4),
            "k_acc": [round(float(v), 4) for v in (k_correct.float() / N_SEQ).tolist()],
            "k_ce": [round(float(v), 4) for v in (k_loss_sum / N_SEQ).tolist()],
        },
        "induction_matrix": [[round(v, 4) for v in row] for row in ind_matrix],
        "prev_token_matrix": [[round(v, 4) for v in row] for row in prev_matrix],
        "top_induction_heads": ind_heads[:8],
        "top_prev_token_heads": prev_heads[:5],
        "num_strong_induction_heads_gt_03": sum(1 for d in ind_heads if d["score"] > 0.30),
        "num_strong_induction_heads_gt_05": sum(1 for d in ind_heads if d["score"] > 0.50),
        "korean_icl": korean_results,
        "sample_heatmap": sample_heatmap,
    }
    print(
        f"[{name.upper():6s}] half1_ce={half1_ce:.3f} -> half2_ce={half2_ce:.3f} "
        f"(drop={half1_ce-half2_ce:+.3f}) | copy_acc={res['random_copy']['half2_acc']*100:5.1f}% | "
        f"top_ind=L{best_l}H{best_h} ({ind_heads[0]['score']:.3f}) | >0.3: {res['num_strong_induction_heads_gt_03']} heads"
    )
    for kr in korean_results:
        print(
            f"   ICL {kr['id']:22s}: expected='{kr['expected_sub']}' p={kr['expected_first_tok_prob']*100:5.1f}% | "
            f"top1='{kr['top5'][0]['token']}' ({kr['top5'][0]['prob']*100:.1f}%)"
        )
    del model
    if device.type == "mps":
        torch.mps.empty_cache()
    return res


def main() -> None:
    device = resolve_device("auto")
    print(f"[EXP A1] Device: {device}")
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    out_dir = EXP03_DIR / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    for name, path in CHECKPOINTS.items():
        results[name] = evaluate_model(name, path, tok, device)

    out_path = out_dir / "exp03_induction_head.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    main()
