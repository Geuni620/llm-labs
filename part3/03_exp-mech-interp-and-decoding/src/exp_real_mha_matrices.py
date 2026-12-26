"""Extract real Multi-Head Attention weight matrices from our trained Large (90.38M) & Medium (33.83M).

Saves exact post-RoPE, post-QKNorm causal softmax attention matrices for:
1. Coreference sentence: "어제 아이가 부엌에서 사과를 씻어서 그것을 먹었다."
   - Real heads showing object/coref ('그것을' -> '사과를'), subject ('그것을' -> '아이가'),
     location/verb, and previous-token local syntax.
2. Pattern induction sentence: "철수는 사과를 좋아한다. 영희는 배를 좋아한다. 철수는"
   - Real induction head ('수는' -> '사과를' 93.4%), prev-token head ('철' 81.4%), boundary head ('.' 85.8%).

Output:
  - part3/03_exp-mech-interp-and-decoding/reports/exp03_real_mha_matrices.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer

EXP03_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP03_DIR / "src"))
from exp_induction_head import CHECKPOINTS, TOKENIZER_PATH, forward_with_attentions, load_model  # noqa: E402
from data import BOS_ID  # noqa: E402
from train import resolve_device  # noqa: E402


def clean_tok(t: str) -> str:
    return t.strip() if t.strip() else t


def extract_for_sentence(
    model,
    tok: Tokenizer,
    sentence: str,
    selected_heads: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    enc = tok.encode(sentence)
    ids = [BOS_ID] + enc.ids
    raw_tokens = ["<bos>"] + [tok.decode([i]) for i in enc.ids]
    display_tokens = ["<bos>"] + [clean_tok(tok.decode([i])) for i in enc.ids]

    inp = torch.tensor([ids], dtype=torch.long, device=device)
    _, attns = forward_with_attentions(model, inp)
    T = len(ids)

    heads_out = []
    for spec in selected_heads:
        l, h = spec["layer"], spec["head"]
        mat = attns[l][0, h].tolist()  # (T, T)
        # Verify row sums == 1.0 and upper triangle == 0.0
        for i in range(T):
            row_sum = sum(mat[i])
            assert abs(row_sum - 1.0) < 1e-4, f"Row sum mismatch at L{l}H{h} row {i}: {row_sum}"
            for j in range(i + 1, T):
                assert mat[i][j] == 0.0, f"Causal mask violation at ({i},{j})"
        heads_out.append(
            {
                "id": f"L{l}H{h}",
                "layer": l,
                "head": h,
                "role_ko": spec["role_ko"],
                "highlight_query": spec["highlight_query"],
                "highlight_key": spec["highlight_key"],
                "highlight_weight": round(float(mat[spec["highlight_query"]][spec["highlight_key"]]), 4),
                "matrix": [[round(float(v), 4) for v in row] for row in mat],
            }
        )

    return {
        "sentence": sentence,
        "token_ids": ids,
        "raw_tokens": raw_tokens,
        "tokens": display_tokens,
        "heads": heads_out,
    }


def main() -> None:
    device = resolve_device("auto")
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    model, ckpt = load_model(CHECKPOINTS["large"], device)

    # First inspect best '부엌' / '씻' heads at query='그것을'(9) or '먹'(10) on coref_apple
    sent_coref = "어제 아이가 부엌에서 사과를 씻어서 그것을 먹었다."
    enc = tok.encode(sent_coref)
    ids = [BOS_ID] + enc.ids
    labels = ["<bos>"] + [tok.decode([i]) for i in enc.ids]
    _, attns = forward_with_attentions(model, torch.tensor([ids], dtype=torch.long, device=device))

    best_loc = (0.0, 0, 0)
    best_verb = (0.0, 0, 0)
    for l, a in enumerate(attns):
        for h in range(a.size(1)):
            mat = a[0, h]
            # col 4 = ' 부엌', col 7 = ' 씻', row 9 = ' 그것을', row 10 = ' 먹'
            v_loc = float(mat[9, 4].item())
            v_verb = float(mat[9, 7].item())
            if v_loc > best_loc[0]:
                best_loc = (v_loc, l, h)
            if v_verb > best_verb[0]:
                best_verb = (v_verb, l, h)
    print(f"[COREF EXTRA] best '그것을'(9)->'부엌'(4): L{best_loc[1]}H{best_loc[2]} = {best_loc[0]:.3f}")
    print(f"[COREF EXTRA] best '그것을'(9)->'씻'(7):   L{best_verb[1]}H{best_verb[2]} = {best_verb[0]:.3f}")

    # Also check L12H7 row 9 full distribution and L11H6 row 9 full distribution
    for l, h, desc in [(12, 7, "object"), (11, 6, "subject"), (best_loc[1], best_loc[2], "location"), (3, 8, "prev_tok")]:
        row9 = attns[l][0, h][9].tolist()
        top3 = sorted([(v, j, labels[j]) for j, v in enumerate(row9)], reverse=True)[:4]
        print(f"  L{l:2d}H{h} ({desc:8s}) row 9 ('그것을'): " + ", ".join(f"{lbl}({j})={v:.3f}" for v, j, lbl in top3))

    coref_heads = [
        {"layer": 12, "head": 7, "role_ko": "지시 대상 집중 (그것을 → 사과를)", "highlight_query": 9, "highlight_key": 6},
        {"layer": 11, "head": 6, "role_ko": "주어 추적 (그것을 → 아이가)", "highlight_query": 9, "highlight_key": 3},
        {"layer": best_loc[1], "head": best_loc[2], "role_ko": "장소 문맥 (그것을 → 부엌)", "highlight_query": 9, "highlight_key": 4},
        {"layer": 3, "head": 8, "role_ko": "직전 단어 구문 (t → t-1)", "highlight_query": 9, "highlight_key": 8},
    ]

    sent_icl = "철수는 사과를 좋아한다. 영희는 배를 좋아한다. 철수는"
    icl_heads = [
        {"layer": 11, "head": 3, "role_ko": "인덕션 복사 (철수는 → 사과를)", "highlight_query": 12, "highlight_key": 3},
        {"layer": 3, "head": 8, "role_ko": "직전 토큰 결합 (수는 → 철)", "highlight_query": 12, "highlight_key": 11},
        {"layer": 7, "head": 5, "role_ko": "문장 경계 추적 (수는 → 마침표)", "highlight_query": 12, "highlight_key": 10},
    ]

    out = {
        "meta": {
            "model": "Large (90.38M, ModernGPT)",
            "checkpoint": "part3/02_exp-scaling-and-temp/checkpoints/tf_exp02_large/best.pt",
            "checkpoint_step": ckpt.get("step"),
            "n_layers": model.cfg.n_layers,
            "n_heads": model.cfg.n_heads,
            "d_model": model.cfg.d_model,
            "head_dim": model.cfg.head_dim,
            "note": "Exact post-QKNorm, post-RoPE causal softmax attention weights extracted from our trained Korean Wikipedia GPT.",
        },
        "examples": {
            "coref_apple": extract_for_sentence(model, tok, sent_coref, coref_heads, device),
            "icl_fruit": extract_for_sentence(model, tok, sent_icl, icl_heads, device),
        },
    }

    out_path = EXP03_DIR / "reports/exp03_real_mha_matrices.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    main()
