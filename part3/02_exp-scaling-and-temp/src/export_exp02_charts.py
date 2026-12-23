"""Export publication-ready 2x Retina PNG charts & dashboard HTML for Part 3 Exp 02.

Reads real logs and reports from:
  - part3/01_exp-ko-wiki-tf (Medium 33.83M, 4 epochs, Part 2 baseline)
  - part3/02_exp-scaling-and-temp (Tiny 8.95M 4ep, Large 90.38M 3ep, 3x5 Temp Sweep)

Outputs:
  - part3/02_exp-scaling-and-temp/reports/blog_assets/01_scaling_val_curves.png
  - part3/02_exp-scaling-and-temp/reports/blog_assets/02_scaling_law_params.png
  - part3/02_exp-scaling-and-temp/reports/blog_assets/03_overfitting_gap_and_best_vs_last.png
  - part3/02_exp-scaling-and-temp/reports/blog_assets/04_temperature_sweep_3x5.png
  - part3/02_exp-scaling-and-temp/reports/exp02_dashboard.html
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

EXP02_DIR = Path(__file__).resolve().parents[1]
EXP01_DIR = EXP02_DIR.parent / "01_exp-ko-wiki-tf"
OUT_DIR = EXP02_DIR / "reports/blog_assets"
DASHBOARD_HTML = EXP02_DIR / "reports/exp02_dashboard.html"
CHROME_BIN = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

STEPS_PER_EPOCH = 25579

COLORS = {
    "tiny": "#f59e0b",    # amber-500
    "medium": "#2563eb",  # blue-600
    "large": "#059669",   # emerald-600
    "part2": "#dc2626",   # red-600
    "slate": "#475569",
    "grid": "#e2e8f0",
}


def load_run(metrics_path: Path, best_eval_path: Path, last_eval_path: Path | None) -> dict:
    rows = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    trains = [r for r in rows if r.get("event") == "train"]
    vals = [r for r in rows if r.get("event") == "val"]
    best_full = json.loads(best_eval_path.read_text(encoding="utf-8"))
    last_full = json.loads(last_eval_path.read_text(encoding="utf-8")) if last_eval_path else best_full

    best_step = best_full["checkpoint_step"]
    best_500 = min(vals, key=lambda r: abs(r["step"] - best_step))
    val_offset = best_full["metrics"]["ce_loss"] - best_500["val_ce_loss"]

    val_pts = []
    for v in vals:
        nearby = [t["train_ce_loss"] for t in trains if v["step"] - 3000 <= t["step"] <= v["step"]]
        tr_avg = sum(nearby) / len(nearby) if nearby else v["val_ce_loss"]
        est_full_ce = v["val_ce_loss"] + val_offset
        val_pts.append(
            {
                "step": v["step"],
                "epoch": v["step"] / STEPS_PER_EPOCH,
                "val_ce": v["val_ce_loss"],
                "val_ppl": v["val_ppl"],
                "val_bpb": v["val_bpb"],
                "est_full_ce": est_full_ce,
                "train_ma": tr_avg,
                "true_gap": est_full_ce - tr_avg,
                "raw_gap": v["val_ce_loss"] - tr_avg,
                "is_best": bool(v.get("is_best")),
                "min": v["elapsed_sec"] / 60.0,
            }
        )

    return {
        "vals": val_pts,
        "val_offset": val_offset,
        "best_full": {
            "step": best_full["checkpoint_step"],
            "epoch": best_full["checkpoint_step"] / STEPS_PER_EPOCH,
            "ce": best_full["metrics"]["ce_loss"],
            "ppl": best_full["metrics"]["ppl"],
            "bpb": best_full["metrics"]["bpb"],
        },
        "last_full": {
            "step": last_full["checkpoint_step"],
            "epoch": last_full["checkpoint_step"] / STEPS_PER_EPOCH,
            "ce": last_full["metrics"]["ce_loss"],
            "ppl": last_full["metrics"]["ppl"],
            "bpb": last_full["metrics"]["bpb"],
        },
    }


def load_all() -> dict:
    part2 = json.loads((EXP01_DIR / "reports/part2_baseline.json").read_text(encoding="utf-8"))
    runs = {
        "tiny": {
            "label": "Tiny (8.95M)",
            "total_params": 8_948_928,
            "non_emb_params": 2_657_472,
            "epochs": 4,
            **load_run(
                EXP02_DIR / "logs/tf_exp02_tiny/metrics.jsonl",
                EXP02_DIR / "reports/eval_tf_exp02_tiny_best.json",
                EXP02_DIR / "reports/eval_tf_exp02_tiny_last.json",
            ),
        },
        "medium": {
            "label": "Medium (33.83M)",
            "total_params": 33_827_712,
            "non_emb_params": 21_244_800,
            "epochs": 4,
            **load_run(
                EXP01_DIR / "logs/tf_exp01/metrics.jsonl",
                EXP01_DIR / "reports/eval_tf_exp01_best.json",
                None,
            ),
        },
        "large": {
            "label": "Large (90.38M)",
            "total_params": 90_378_112,
            "non_emb_params": 69_406_592,
            "epochs": 3,
            **load_run(
                EXP02_DIR / "logs/tf_exp02_large/metrics.jsonl",
                EXP02_DIR / "reports/eval_tf_exp02_large_best.json",
                EXP02_DIR / "reports/eval_tf_exp02_large_last.json",
            ),
        },
    }

    temps = {}
    for k in ("tiny", "medium", "large"):
        temps[k] = json.loads((EXP02_DIR / f"reports/temp_sweep_{k}.json").read_text(encoding="utf-8"))

    return {
        "runs": runs,
        "temps": temps,
        "part2_bpb": part2["full_validation"]["bpb"],
    }


def poly_path(pts: list[tuple[float, float]]) -> str:
    if not pts:
        return ""
    return " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))


def wrap_html(title: str, width: int, height: int, body: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<title>{title}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: {width}px;
    height: {height}px;
    overflow: hidden;
    background: #ffffff;
    color: #0f172a;
    font-family: -apple-system, BlinkMacSystemFont, "Apple SD Gothic Neo", "Pretendard", "Noto Sans KR", sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .frame {{
    width: {width}px;
    height: {height}px;
    padding: 26px 30px 20px 30px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    background: #ffffff;
  }}
  .head {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 16px;
  }}
  .title {{
    font-size: 20px;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: #0f172a;
    margin-bottom: 4px;
  }}
  .subtitle {{
    font-size: 13px;
    color: #475569;
  }}
  .pill {{
    font-size: 12px;
    font-weight: 700;
    padding: 5px 11px;
    border-radius: 999px;
    background: #f1f5f9;
    color: #0f172a;
    border: 1px solid #e2e8f0;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    white-space: nowrap;
  }}
  .legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 16px;
    font-size: 12px;
    color: #334155;
    margin-top: 8px;
    margin-bottom: 4px;
  }}
  .leg-item {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-weight: 600;
  }}
  .sw {{
    width: 16px;
    height: 3px;
    border-radius: 2px;
    display: inline-block;
  }}
  .sw.dash {{
    height: 0;
    border-top: 2.5px dashed currentColor;
  }}
  .sw.dot {{
    width: 9px;
    height: 9px;
    border-radius: 50%;
  }}
  .two-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 18px;
    flex: 1;
    margin: 10px 0 6px 0;
  }}
  .subpanel {{
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 14px 16px 10px 16px;
    background: #fafcff;
    display: flex;
    flex-direction: column;
  }}
  .sub-h {{
    font-size: 14px;
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 2px;
  }}
  .sub-s {{
    font-size: 11.5px;
    color: #64748b;
    margin-bottom: 6px;
  }}
  .foot {{
    font-size: 11px;
    color: #64748b;
    display: flex;
    justify-content: space-between;
    border-top: 1px solid #f1f5f9;
    padding-top: 8px;
  }}
  .mono {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
</style>
</head>
<body>{body}</body>
</html>
"""


def build_chart1_scaling_curves(data: dict) -> tuple[str, int, int]:
    """Chart 1: 3-Model Validation BPB curves across epochs + Part 2 baseline."""
    W, H = 960, 545
    sw, sh = 900, 355
    pl, pr, pt, pb = 56, 36, 20, 36
    pw, ph = sw - pl - pr, sh - pt - pb
    x_max = 4.15
    y_min, y_max = 1.00, 1.55

    xs = lambda ep: pl + (ep / x_max) * pw
    ys = lambda v: pt + (1.0 - (v - y_min) / (y_max - y_min)) * ph

    svg = []
    for yv in [1.00, 1.10, 1.20, 1.30, 1.40, 1.50]:
        y = ys(yv)
        svg.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{pl+pw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        svg.append(f'<text x="{pl-10}" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="#64748b" class="mono">{yv:.2f}</text>')

    for ep in [0, 1, 2, 3, 4]:
        x = xs(ep)
        svg.append(f'<line x1="{x:.1f}" y1="{pt}" x2="{x:.1f}" y2="{pt+ph}" stroke="#f1f5f9" stroke-width="1"/>')
        svg.append(f'<text x="{x:.1f}" y="{pt+ph+20}" text-anchor="middle" font-size="11" fill="#475569" font-weight="600">Epoch {ep}</text>')

    p2_y = ys(data["part2_bpb"])
    svg.append(f'<line x1="{pl}" y1="{p2_y:.1f}" x2="{pl+pw}" y2="{p2_y:.1f}" stroke="{COLORS["part2"]}" stroke-width="1.8" stroke-dasharray="6,4"/>')
    svg.append(f'<rect x="{pl+pw-256}" y="{p2_y-24:.1f}" width="252" height="20" rx="5" fill="#fef2f2" stroke="#fecaca"/>')
    svg.append(f'<text x="{pl+pw-130}" y="{p2_y-10:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="{COLORS["part2"]}">Part 2 Kiwi NPLM (25M): 1.3417 bpb</text>')

    for key in ("tiny", "medium", "large"):
        run = data["runs"][key]
        color = COLORS[key]
        pts = [(xs(v["epoch"]), ys(v["val_bpb"])) for v in run["vals"] if v["val_bpb"] <= y_max]
        svg.append(f'<path d="{poly_path(pts)}" fill="none" stroke="{color}" stroke-width="2.6" stroke-linejoin="round"/>')
        bf = run["best_full"]
        bx, by = xs(bf["epoch"]), ys(bf["bpb"])
        svg.append(f'<circle cx="{bx:.1f}" cy="{by:.1f}" r="5.5" fill="{color}" stroke="#ffffff" stroke-width="2"/>')

    # Crossover annotation placed cleanly BELOW-LEFT without touching Epoch 2 label
    cx, cy = xs(1.88), ys(1.0825)
    svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.2" fill="#ffffff" stroke="{COLORS["large"]}" stroke-width="2.2"/>')
    svg.append(f'<line x1="{cx-4:.1f}" y1="{cy+5:.1f}" x2="{cx-55:.1f}" y2="{cy+28:.1f}" stroke="{COLORS["large"]}" stroke-width="1.3" stroke-dasharray="3,2"/>')
    svg.append(f'<rect x="{cx-255:.1f}" y="{cy+20:.1f}" width="206" height="34" rx="6" fill="#ecfdf5" stroke="#a7f3d0"/>')
    svg.append(f'<text x="{cx-152:.1f}" y="{cy+34:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="#047857">Large, Epoch 1.88만에</text>')
    svg.append(f'<text x="{cx-152:.1f}" y="{cy+48:.1f}" text-anchor="middle" font-size="10.5" fill="#065f46">Medium 4에폭 최종 성능 돌파</text>')

    # Full Val callout badges with generous width (268px) and clean non-overlapping anchors
    callouts = [
        ("tiny",   "Tiny Full Val: 1.2578 bpb (PPL 138.4)",   3.83, 1.2578, pl + pw - 270, ys(1.2578) - 24),
        ("medium", "Medium Full Val: 1.1173 bpb (PPL 79.8)",  4.00, 1.1173, pl + pw - 270, ys(1.1173) - 24),
        ("large",  "Large Full Val: 1.0588 bpb (PPL 63.4)",   2.97, 1.0588, pl + pw - 270, ys(1.0588) + 12),
    ]
    for key, text, ep, bpb, bx, by in callouts:
        color = COLORS[key]
        px, py = xs(ep), ys(bpb)
        svg.append(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{bx+60:.1f}" y2="{by:.1f}" stroke="{color}" stroke-width="1" stroke-opacity="0.45"/>')
        svg.append(f'<rect x="{bx:.1f}" y="{by-12:.1f}" width="268" height="21" rx="5" fill="#ffffff" fill-opacity="0.96" stroke="{color}" stroke-width="1.3"/>')
        svg.append(f'<text x="{bx+134:.1f}" y="{by+2:.1f}" text-anchor="middle" font-size="10.8" font-weight="700" fill="{color}" class="mono">{text}</text>')

    svg.append(f'<text x="16" y="{pt+ph/2:.1f}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#334155" transform="rotate(-90 16 {pt+ph/2:.1f})">Validation BPB (낮을수록 우수)</text>')

    body = f"""
    <div class="frame">
      <div>
        <div class="head">
          <div>
            <div class="title">모델 크기 스케일링 곡선 — Tiny (8.95M) vs Medium (33.83M) vs Large (90.38M)</div>
            <div class="subtitle">동일 한국어 위키 BPE 32,768 코퍼스 (172M 학습 토큰, ctx=256) · 실선: 500블록 검증 / 원점: 전체 검증(51,501블록) best.pt</div>
          </div>
          <div class="pill">Large -21.1% vs Part 2</div>
        </div>
        <div class="legend">
          <span class="leg-item"><span class="sw" style="background:{COLORS['tiny']}"></span>Tiny 8.95M (4ep, 53분)</span>
          <span class="leg-item"><span class="sw" style="background:{COLORS['medium']}"></span>Medium 33.83M (4ep, 143분)</span>
          <span class="leg-item"><span class="sw" style="background:{COLORS['large']}"></span>Large 90.38M (3ep, 248분)</span>
          <span class="leg-item" style="color:{COLORS['part2']}"><span class="sw dash"></span>Part 2 Kiwi NPLM (1.3417 bpb)</span>
          <span class="leg-item"><span class="sw dot" style="background:#334155"></span>Full Val best.pt (10.56M 타깃)</span>
        </div>
      </div>
      <svg width="{sw}" height="{sh}" viewBox="0 0 {sw} {sh}">{"".join(svg)}</svg>
      <div class="foot">
        <span>동일 Epoch 3(500블록): Tiny 1.2641 → Medium 1.1215 → Large 1.0234 bpb (전체 검증은 500블록 대비 +0.09~0.14 CE 높음)</span>
        <span class="mono">hong-labs · part3/02_exp-scaling-and-temp</span>
      </div>
    </div>
    """
    return wrap_html("Exp02 Scaling Curves", W, H, body), W, H


def build_chart2_scaling_law(data: dict) -> tuple[str, int, int]:
    """Chart 2: Parameter Scaling Law (Log-X Params vs Full Val PPL & BPB + Non-Emb Breakdown)."""
    W, H = 960, 500
    # Two-panel layout: Left = Log-scale Total & Non-Emb Params vs Full Val PPL; Right = Parameter Composition & Token Efficiency
    lw, lh = 415, 295
    pl, pr, pt, pb = 54, 24, 18, 42
    pw, ph = lw - pl - pr, lh - pt - pb

    # Left panel: X = log10(total_params in M) from 5M to 130M; Y = Full Val PPL (40 to 160)
    lx_min, lx_max = math.log10(6.0), math.log10(130.0)
    ly_min, ly_max = 45.0, 155.0
    xs = lambda m: pl + (math.log10(m) - lx_min) / (lx_max - lx_min) * pw
    ys = lambda v: pt + (1.0 - (v - ly_min) / (ly_max - ly_min)) * ph

    svg_l = []
    for yv in [50, 75, 100, 125, 150]:
        y = ys(yv)
        svg_l.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{pl+pw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        svg_l.append(f'<text x="{pl-8}" y="{y+4:.1f}" text-anchor="end" font-size="10.5" fill="#64748b" class="mono">{yv}</text>')
    for xm in [10, 30, 100]:
        x = xs(xm)
        svg_l.append(f'<line x1="{x:.1f}" y1="{pt}" x2="{x:.1f}" y2="{pt+ph}" stroke="#f1f5f9" stroke-width="1"/>')
        svg_l.append(f'<text x="{x:.1f}" y="{pt+ph+18}" text-anchor="middle" font-size="10.5" fill="#475569" class="mono">{xm}M</text>')

    pts = []
    for key in ("tiny", "medium", "large"):
        r = data["runs"][key]
        m = r["total_params"] / 1e6
        ppl = r["best_full"]["ppl"]
        pts.append((xs(m), ys(ppl), key, m, ppl, r["best_full"]["bpb"]))

    svg_l.append(f'<path d="{poly_path([(p[0], p[1]) for p in pts])}" fill="none" stroke="#0f172a" stroke-width="2.2" stroke-dasharray="5,3"/>')
    for x, y, key, m, ppl, bpb in pts:
        c = COLORS[key]
        svg_l.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{c}" stroke="#ffffff" stroke-width="2"/>')
        if key == "tiny":
            dx, dy, anchor = 12, -8, "start"
        elif key == "medium":
            dx, dy, anchor = 12, -16, "start"
        else:
            dx, dy, anchor = -10, 18, "end"
        svg_l.append(f'<text x="{x+dx:.1f}" y="{y+dy:.1f}" text-anchor="{anchor}" font-size="11.5" font-weight="800" fill="{c}">{key.upper()} ({m:.1f}M)</text>')
        svg_l.append(f'<text x="{x+dx:.1f}" y="{y+dy+14:.1f}" text-anchor="{anchor}" font-size="10.5" font-weight="600" fill="#334155" class="mono">PPL {ppl:.2f} · {bpb:.4f} bpb</text>')

    svg_l.append(f'<text x="{pl+pw/2:.1f}" y="{lh-4}" text-anchor="middle" font-size="11" font-weight="700" fill="#334155">총 파라미터 수 (로그 스케일, M)</text>')
    svg_l.append(f'<text x="14" y="{pt+ph/2:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="#334155" transform="rotate(-90 14 {pt+ph/2:.1f})">Full Val PPL (낮을수록 우수)</text>')

    # Right panel: Stacked horizontal bar of Embedding vs Transformer Block params + non-emb multiplier
    svg_r = []
    bar_y = [52, 134, 216]
    max_m = 95.0
    bx0, bw = 82, 290
    for idx, key in enumerate(("tiny", "medium", "large")):
        r = data["runs"][key]
        tot = r["total_params"] / 1e6
        non_emb = r["non_emb_params"] / 1e6
        emb = tot - non_emb
        y = bar_y[idx]
        w_emb = (emb / max_m) * bw
        w_blk = (non_emb / max_m) * bw
        c = COLORS[key]
        svg_r.append(f'<text x="{bx0-10}" y="{y+16}" text-anchor="end" font-size="12" font-weight="800" fill="{c}">{key.upper()}</text>')
        svg_r.append(f'<text x="{bx0-10}" y="{y+30}" text-anchor="end" font-size="10" fill="#64748b" class="mono">{tot:.2f}M</text>')
        # Embedding bar (slate)
        svg_r.append(f'<rect x="{bx0}" y="{y}" width="{w_emb:.1f}" height="34" rx="4" fill="#cbd5e1" stroke="#94a3b8"/>')
        # Transformer block bar (model color)
        svg_r.append(f'<rect x="{bx0+w_emb:.1f}" y="{y}" width="{w_blk:.1f}" height="34" rx="4" fill="{c}" fill-opacity="0.88"/>')
        emb_pct = emb / tot * 100
        blk_pct = non_emb / tot * 100
        svg_r.append(f'<text x="{bx0}" y="{y-7}" font-size="10.5" fill="#475569" class="mono">임베딩 {emb:.1f}M ({emb_pct:.0f}%) + 블록 {non_emb:.1f}M ({blk_pct:.0f}%)</text>')
        # Right badge: 20-prompt CUDA summary
        p20 = {"tiny": "EOS 86.7% · rep4 12.6%", "medium": "EOS 96.7% · rep4 3.5%", "large": "EOS 100% · rep4 2.7%"}[key]
        svg_r.append(f'<text x="{bx0}" y="{y+49}" font-size="10.5" font-weight="600" fill="#0f172a">20-프롬프트(CUDA): {p20}</text>')

    svg_r.append(f'<rect x="{bx0}" y="274" width="12" height="10" rx="2" fill="#cbd5e1" stroke="#94a3b8"/>')
    svg_r.append(f'<text x="{bx0+18}" y="283" font-size="10.5" fill="#475569">토큰 임베딩 (vocab 32,768 × d_model, 가중치 공유)</text>')

    body = f"""
    <div class="frame">
      <div>
        <div class="head">
          <div>
            <div class="title">스케일링 법칙 & 파라미터 구조 — 총 10.1배, 실제 연산 블록은 26.1배 확장</div>
            <div class="subtitle">vocab=32,768 고정 시 작은 모델은 파라미터의 70%가 임베딩 표에 묶이지만, Large는 77%가 Transformer 연산 블록에 집중됨</div>
          </div>
          <div class="pill">PPL 138.4 → 79.8 → 63.4</div>
        </div>
      </div>
      <div class="two-grid">
        <div class="subpanel">
          <div class="sub-h">파라미터 규모 vs Full Val Perplexity</div>
          <div class="sub-s">전체 검증 51,501블록 (10,564,007 타깃) 순수 Cross-Entropy 기준</div>
          <svg width="{lw}" height="{lh}" viewBox="0 0 {lw} {lh}">{"".join(svg_l)}</svg>
        </div>
        <div class="subpanel">
          <div class="sub-h">임베딩 vs Transformer 블록 비중 & 생성 품질</div>
          <div class="sub-s">Tiny 2.66M → Medium 21.24M (8.0×) → Large 69.41M (26.1×)</div>
          <svg width="{lw}" height="{lh}" viewBox="0 0 {lw} {lh}">{"".join(svg_r)}</svg>
        </div>
      </div>
      <div class="foot">
        <span>Epoch 3 동일 토큰 노출(500블록): Tiny 141.83 → Medium 81.10 (-42.8%) → Large 55.22 (-31.9%) PPL</span>
        <span class="mono">head_dim=64 고정 · GQA/MHA · SwiGLU · RMSNorm</span>
      </div>
    </div>
    """
    return wrap_html("Exp02 Scaling Law", W, H, body), W, H


def build_chart3_overfitting(data: dict) -> tuple[str, int, int]:
    """Chart 3: Generalization Gap (Est Full Val - Train CE) + best.pt vs last.pt zoom."""
    W, H = 960, 500
    lw, lh = 415, 295
    pl, pr, pt, pb = 54, 18, 18, 38
    pw, ph = lw - pl - pr, lh - pt - pb

    # Left panel: X = Epoch (0.5 to 4.05), Y = True Generalization Gap (-0.05 to +0.25)
    x_min, x_max = 0.5, 4.1
    y_min, y_max = -0.04, 0.26
    xs = lambda e: pl + (e - x_min) / (x_max - x_min) * pw
    ys = lambda v: pt + (1.0 - (v - y_min) / (y_max - y_min)) * ph

    svg_l = []
    for yv in [0.00, 0.05, 0.10, 0.15, 0.20, 0.25]:
        y = ys(yv)
        stroke = "#94a3b8" if yv == 0 else "#e2e8f0"
        dash = ' stroke-dasharray="4,3"' if yv == 0 else ""
        svg_l.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{pl+pw}" y2="{y:.1f}" stroke="{stroke}" stroke-width="1"{dash}/>')
        svg_l.append(f'<text x="{pl-8}" y="{y+4:.1f}" text-anchor="end" font-size="10.5" fill="#64748b" class="mono">{yv:+.2f}</text>')
    for ep in [1, 2, 3, 4]:
        x = xs(ep)
        svg_l.append(f'<line x1="{x:.1f}" y1="{pt}" x2="{x:.1f}" y2="{pt+ph}" stroke="#f1f5f9" stroke-width="1"/>')
        svg_l.append(f'<text x="{x:.1f}" y="{pt+ph+18}" text-anchor="middle" font-size="10.5" fill="#475569">Ep {ep}</text>')

    for key in ("tiny", "medium", "large"):
        r = data["runs"][key]
        c = COLORS[key]
        pts = [(xs(v["epoch"]), ys(v["true_gap"])) for v in r["vals"] if v["epoch"] >= 0.5]
        svg_l.append(f'<path d="{poly_path(pts)}" fill="none" stroke="{c}" stroke-width="2.4" stroke-linejoin="round"/>')
        last = r["vals"][-1]
        svg_l.append(f'<circle cx="{xs(last["epoch"]):.1f}" cy="{ys(last["true_gap"]):.1f}" r="4.5" fill="{c}" stroke="#fff" stroke-width="1.5"/>')

    # Annotate Epoch 3.0 gap comparison
    svg_l.append(f'<rect x="{pl+6}" y="{pt+6}" width="214" height="58" rx="6" fill="#ffffff" fill-opacity="0.93" stroke="#cbd5e1"/>')
    svg_l.append(f'<text x="{pl+14}" y="{pt+22}" font-size="10.5" font-weight="800" fill="#0f172a">동일 Epoch 3.0 일반화 갭 (Val − Train)</text>')
    svg_l.append(f'<text x="{pl+14}" y="{pt+37}" font-size="10.5" fill="{COLORS["large"]}" font-weight="700" class="mono">Large : +0.183 CE (가장 큰 갭)</text>')
    svg_l.append(f'<text x="{pl+14}" y="{pt+52}" font-size="10.5" fill="#475569" class="mono">Medium: +0.094 · Tiny: +0.059</text>')

    svg_l.append(f'<text x="{pl+pw/2:.1f}" y="{lh-4}" text-anchor="middle" font-size="11" font-weight="700" fill="#334155">학습 Epoch</text>')
    svg_l.append(f'<text x="14" y="{pt+ph/2:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#334155" transform="rotate(-90 14 {pt+ph/2:.1f})">일반화 갭 (Est. Full Val − Train)</text>')

    # Right panel: Two stacked mini-zoom charts showing best.pt != last.pt for Tiny and Large!
    svg_r = []
    zoom_specs = [
        ("tiny",  "Tiny (90k→102k)",  90000, 102316, 4.828, 4.872, 14, 134, "Full Val: 4.9300 < 4.9310 (-0.14 PPL)"),
        ("large", "Large (66k→76.7k)", 66000,  76737, 4.000, 4.072, 162, 282, "Full Val: 4.1498 < 4.1506 (-0.05 PPL)"),
    ]
    for key, heading, s0, s1, y0, y1, top_y, bot_y, note in zoom_specs:
        c = COLORS[key]
        r = data["runs"][key]
        zpl, zpr = 48, 14
        zpw = lw - zpl - zpr
        zph = bot_y - top_y - 24
        zy_top = top_y + 18
        zx = lambda s: zpl + (s - s0) / (s1 - s0) * zpw
        zy = lambda v: zy_top + (1.0 - (v - y0) / (y1 - y0)) * zph

        svg_r.append(f'<text x="{zpl}" y="{top_y+11}" font-size="11.5" font-weight="800" fill="{c}">{heading}</text>')
        svg_r.append(f'<text x="{lw-zpr}" y="{top_y+11}" text-anchor="end" font-size="10" fill="#475569" class="mono">{note}</text>')
        svg_r.append(f'<rect x="{zpl}" y="{zy_top}" width="{zpw}" height="{zph}" rx="4" fill="#ffffff" stroke="#e2e8f0"/>')

        sub = [v for v in r["vals"] if s0 <= v["step"] <= s1]
        pts = [(zx(v["step"]), zy(v["val_ce"])) for v in sub]
        svg_r.append(f'<path d="{poly_path(pts)}" fill="none" stroke="{c}" stroke-width="2.2"/>')
        for v in sub:
            px, py = zx(v["step"]), zy(v["val_ce"])
            is_best_pt = (v["step"] == r["best_full"]["step"])
            is_last_pt = (v["step"] == sub[-1]["step"])
            if is_best_pt:
                svg_r.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5.5" fill="{c}" stroke="#ffffff" stroke-width="2"/>')
                by_lbl = py + 15 if key == "tiny" else py - 12
                bx_lbl = px - 12
                svg_r.append(f'<text x="{bx_lbl:.1f}" y="{by_lbl:.1f}" text-anchor="end" font-size="10" font-weight="800" fill="{c}" class="mono">best @{v["step"]//1000}k ({v["val_ce"]:.4f})</text>')
            elif is_last_pt:
                svg_r.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="#dc2626" stroke="#ffffff" stroke-width="1.5"/>')
                ly_lbl = py + 16 if key == "tiny" else py + 14
                svg_r.append(f'<text x="{px-4:.1f}" y="{ly_lbl:.1f}" text-anchor="end" font-size="9.5" font-weight="700" fill="#dc2626" class="mono">last ({v["val_ce"]:.4f}) ↑</text>')
            else:
                svg_r.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.5" fill="{c}" fill-opacity="0.5"/>')

        svg_r.append(f'<text x="{zpl-6}" y="{zy_top+9}" text-anchor="end" font-size="9.5" fill="#64748b" class="mono">{y1:.3f}</text>')
        svg_r.append(f'<text x="{zpl-6}" y="{zy_top+zph}" text-anchor="end" font-size="9.5" fill="#64748b" class="mono">{y0:.3f}</text>')

    body = f"""
    <div class="frame">
      <div>
        <div class="head">
          <div>
            <div class="title">과적합 & best.pt vs last.pt 검증 — Large에서 일반화 갭이 가장 빠르게 벌어짐</div>
            <div class="subtitle">동일 172M 데이터 반복 시 Large는 2~3에폭에 갭이 +0.18~0.21까지 확대 · Tiny·Large 모두 마지막 스텝 직전 반등해 best.pt가 우세</div>
          </div>
          <div class="pill">best.pt ≠ last.pt 실측</div>
        </div>
        <div class="legend">
          <span class="leg-item"><span class="sw" style="background:{COLORS['tiny']}"></span>Tiny 8.95M (과소적합 성향)</span>
          <span class="leg-item"><span class="sw" style="background:{COLORS['medium']}"></span>Medium 33.83M (균형 수렴)</span>
          <span class="leg-item"><span class="sw" style="background:{COLORS['large']}"></span>Large 90.38M (가장 빠른 갭 확대)</span>
          <span class="leg-item"><span class="sw dot" style="background:#dc2626"></span>last.pt (반등 스텝)</span>
        </div>
      </div>
      <div class="two-grid">
        <div class="subpanel">
          <div class="sub-h">에폭별 일반화 갭 (Est. Full Val CE − Train CE)</div>
          <div class="sub-s">500블록 검증의 난이도 편차(+0.09~0.14 CE)를 Full Val 기준으로 보정</div>
          <svg width="{lw}" height="{lh}" viewBox="0 0 {lw} {lh}">{"".join(svg_l)}</svg>
        </div>
        <div class="subpanel">
          <div class="sub-h">학습 후반부 검증 곡선 확대 (best.pt 보호 효과)</div>
          <div class="sub-s">마지막 측정이 소폭 반등해도 최저 검증 체크포인트(best.pt)가 자동 보존됨</div>
          <svg width="{lw}" height="{lh}" viewBox="0 0 {lw} {lh}">{"".join(svg_r)}</svg>
        </div>
      </div>
      <div class="foot">
        <span>주의: Large는 3에폭까지 val_ce 자체는 여전히 하강 중(완전 발산 전 단계)이나, Train CE가 훨씬 빨리 떨어져 갭이 3.1× 벌어짐</span>
        <span class="mono">hong-labs · part3/02_exp-scaling-and-temp</span>
      </div>
    </div>
    """
    return wrap_html("Exp02 Overfitting", W, H, body), W, H


def build_chart4_temperature(data: dict) -> tuple[str, int, int]:
    """Chart 4: 3x5 Temperature Sweep (Repetition Rate vs EOS/Diversity)."""
    W, H = 960, 525
    lw, lh = 415, 290
    pl, pr, pt, pb = 50, 20, 18, 38
    pw, ph = lw - pl - pr, lh - pt - pb

    temps = [0.0, 0.3, 0.7, 1.0, 1.3]
    tx = lambda i: pl + (i / (len(temps) - 1)) * pw

    # Left panel: 4-gram repetition rate (0% to 55%)
    ry = lambda v: pt + (1.0 - v / 55.0) * ph
    svg_l = []
    # Highlight sweet spot T=0.7~1.0
    sx0, sx1 = tx(2) - 14, tx(3) + 14
    svg_l.append(f'<rect x="{sx0:.1f}" y="{pt}" width="{sx1-sx0:.1f}" height="{ph}" fill="#ecfdf5" fill-opacity="0.7"/>')
    svg_l.append(f'<text x="{(sx0+sx1)/2:.1f}" y="{pt+14}" text-anchor="middle" font-size="10" font-weight="700" fill="#047857">권장 구간</text>')

    for yv in [0, 10, 20, 30, 40, 50]:
        y = ry(yv)
        svg_l.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{pl+pw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        svg_l.append(f'<text x="{pl-8}" y="{y+4:.1f}" text-anchor="end" font-size="10.5" fill="#64748b" class="mono">{yv}%</text>')
    for i, t in enumerate(temps):
        x = tx(i)
        svg_l.append(f'<text x="{x:.1f}" y="{pt+ph+18}" text-anchor="middle" font-size="11" font-weight="600" fill="#334155" class="mono">T={t:.1f}</text>')

    for key in ("tiny", "medium", "large"):
        c = COLORS[key]
        rows = data["temps"][key]["summary"]
        pts = [(tx(i), ry(r["avg_rep4_rate"] * 100.0)) for i, r in enumerate(rows)]
        svg_l.append(f'<path d="{poly_path(pts)}" fill="none" stroke="{c}" stroke-width="2.5"/>')
        for idx, (px, py) in enumerate(pts):
            svg_l.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{c}" stroke="#fff" stroke-width="1.5"/>')
            if idx == 2:  # annotate T=0.7
                val = rows[idx]["avg_rep4_rate"] * 100.0
                dy = -10 if key == "tiny" else (-9 if key == "medium" else 15)
                svg_l.append(f'<text x="{px+4:.1f}" y="{py+dy:.1f}" font-size="10" font-weight="700" fill="{c}" class="mono">{val:.1f}%</text>')

    svg_l.append(f'<text x="{pl+pw/2:.1f}" y="{lh-4}" text-anchor="middle" font-size="11" font-weight="700" fill="#334155">Temperature (top_k=50, max_new=120)</text>')
    svg_l.append(f'<text x="14" y="{pt+ph/2:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#334155" transform="rotate(-90 14 {pt+ph/2:.1f})">4-gram 반복률 (rep4 %, 낮을수록 좋음)</text>')

    # Right panel: EOS Stop Rate (solid) & Distinct-2 (dashed) from 40% to 105%
    ey = lambda v: pt + (1.0 - (v - 40.0) / 65.0) * ph
    svg_r = []
    svg_r.append(f'<rect x="{sx0:.1f}" y="{pt}" width="{sx1-sx0:.1f}" height="{ph}" fill="#ecfdf5" fill-opacity="0.7"/>')
    svg_r.append(f'<text x="{(sx0+sx1)/2:.1f}" y="{pt+14}" text-anchor="middle" font-size="10" font-weight="700" fill="#047857">권장 구간</text>')

    for yv in [50, 60, 70, 80, 90, 100]:
        y = ey(yv)
        svg_r.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{pl+pw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        svg_r.append(f'<text x="{pl-8}" y="{y+4:.1f}" text-anchor="end" font-size="10.5" fill="#64748b" class="mono">{yv}%</text>')
    for i, t in enumerate(temps):
        x = tx(i)
        svg_r.append(f'<text x="{x:.1f}" y="{pt+ph+18}" text-anchor="middle" font-size="11" font-weight="600" fill="#334155" class="mono">T={t:.1f}</text>')

    for key in ("tiny", "medium", "large"):
        c = COLORS[key]
        rows = data["temps"][key]["summary"]
        eos_pts = [(tx(i), ey(r["eos_stop_rate"] * 100.0)) for i, r in enumerate(rows)]
        d2_pts = [(tx(i), ey(r["avg_distinct2"] * 100.0)) for i, r in enumerate(rows)]
        svg_r.append(f'<path d="{poly_path(d2_pts)}" fill="none" stroke="{c}" stroke-width="1.8" stroke-dasharray="4,3" stroke-opacity="0.75"/>')
        svg_r.append(f'<path d="{poly_path(eos_pts)}" fill="none" stroke="{c}" stroke-width="2.5"/>')
        for px, py in eos_pts:
            svg_r.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.2" fill="{c}" stroke="#fff" stroke-width="1.5"/>')

    svg_r.append(f'<text x="{pl+pw/2:.1f}" y="{lh-4}" text-anchor="middle" font-size="11" font-weight="700" fill="#334155">Temperature (실선: EOS 종료율 · 점선: Distinct-2)</text>')
    svg_r.append(f'<text x="14" y="{pt+ph/2:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#334155" transform="rotate(-90 14 {pt+ph/2:.1f})">비율 (%)</text>')

    body = f"""
    <div class="frame">
      <div>
        <div class="head">
          <div>
            <div class="title">온도 스윕 (3모델 × 5온도) — 큰 모델도 T≤0.3에선 반복 붕괴, T=0.7~1.0이 최적</div>
            <div class="subtitle">동일 10개 프롬프트 × 2시드(T=0.0은 1시드), 총 270샘플 실측 · T=0.7에서 모델 크기 격차가 가장 선명하게 드러남</div>
          </div>
          <div class="pill">T=0.7 Large rep4 3.1%</div>
        </div>
        <div class="legend">
          <span class="leg-item"><span class="sw" style="background:{COLORS['tiny']}"></span>Tiny 8.95M (CUDA)</span>
          <span class="leg-item"><span class="sw" style="background:{COLORS['medium']}"></span>Medium 33.83M (MPS)</span>
          <span class="leg-item"><span class="sw" style="background:{COLORS['large']}"></span>Large 90.38M (CUDA)</span>
          <span class="leg-item"><span class="sw dash" style="color:#475569"></span>Distinct-2 어휘 다양성</span>
        </div>
      </div>
      <div class="two-grid">
        <div class="subpanel">
          <div class="sub-h">온도별 4-gram 반복률 (rep4 %)</div>
          <div class="sub-s">T≤0.3에서는 Large조차 37~40% 반복 루프에 갇힘 · T=0.7에서 Tiny 17.5% → Large 3.1%</div>
          <svg width="{lw}" height="{lh}" viewBox="0 0 {lw} {lh}">{"".join(svg_l)}</svg>
        </div>
        <div class="subpanel">
          <div class="sub-h">문장 정상 종료율(EOS) & 어휘 다양성(Distinct-2)</div>
          <div class="sub-s">T=0.7~1.0에서 EOS 정점(85~100%) · T=1.3에선 다양성 97%이나 사실 왜곡·이탈 증가</div>
          <svg width="{lw}" height="{lh}" viewBox="0 0 {lw} {lh}">{"".join(svg_r)}</svg>
        </div>
      </div>
      <div class="foot">
        <span>참고: Tiny/Large 스윕은 CUDA, Medium 스윕은 로컬 MPS에서 실행(T=0.0은 RNG 무관). 20-프롬프트(T=0.8)는 3모델 모두 CUDA 동일 조건.</span>
        <span class="mono">hong-labs · part3/02_exp-scaling-and-temp</span>
      </div>
    </div>
    """
    return wrap_html("Exp02 Temperature Sweep", W, H, body), W, H


def build_dashboard_html(data: dict) -> str:
    """Theme-aware responsive HTML dashboard for T3 Code html_preview/html_render."""
    def mini_scaling_svg() -> str:
        w, h = 330, 185
        pl, pr, pt, pb = 38, 12, 12, 26
        pw, ph = w - pl - pr, h - pt - pb
        xs = lambda ep: pl + (ep / 4.15) * pw
        ys = lambda v: pt + (1.0 - (v - 1.00) / 0.55) * ph
        parts = []
        for yv in [1.05, 1.15, 1.25, 1.35, 1.45]:
            y = ys(yv)
            parts.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{pl+pw}" y2="{y:.1f}" stroke="var(--border)"/>')
            parts.append(f'<text x="{pl-5}" y="{y+3.5:.1f}" text-anchor="end" font-size="9.5" fill="var(--muted-foreground)" class="mono">{yv:.2f}</text>')
        for ep in [0, 1, 2, 3, 4]:
            x = xs(ep)
            parts.append(f'<text x="{x:.1f}" y="{pt+ph+15}" text-anchor="middle" font-size="9.5" fill="var(--muted-foreground)">Ep {ep}</text>')
        p2y = ys(data["part2_bpb"])
        parts.append(f'<line x1="{pl}" y1="{p2y:.1f}" x2="{pl+pw}" y2="{p2y:.1f}" stroke="var(--destructive)" stroke-width="1.4" stroke-dasharray="5,3"/>')
        parts.append(f'<text x="{pl+pw-2}" y="{p2y-4:.1f}" text-anchor="end" font-size="9" font-weight="700" fill="var(--destructive)">Part 2 NPLM 1.342</text>')
        chart_c = {"tiny": "var(--chart-3)", "medium": "var(--chart-1)", "large": "var(--chart-2)"}
        for key in ("tiny", "medium", "large"):
            run = data["runs"][key]
            pts = [(xs(v["epoch"]), ys(v["val_bpb"])) for v in run["vals"] if v["val_bpb"] <= 1.55]
            parts.append(f'<path d="{poly_path(pts)}" fill="none" stroke="{chart_c[key]}" stroke-width="2.2"/>')
            bf = run["best_full"]
            parts.append(f'<circle cx="{xs(bf["epoch"]):.1f}" cy="{ys(bf["bpb"]):.1f}" r="4" fill="{chart_c[key]}" stroke="var(--card)" stroke-width="1.5"/>')
        return f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:185px;display:block;">{"".join(parts)}</svg>'

    def mini_gap_svg() -> str:
        w, h = 330, 185
        pl, pr, pt, pb = 42, 12, 12, 26
        pw, ph = w - pl - pr, h - pt - pb
        xs = lambda ep: pl + (ep - 0.5) / 3.6 * pw
        ys = lambda v: pt + (1.0 - (v + 0.03) / 0.28) * ph
        parts = []
        for yv in [0.00, 0.05, 0.10, 0.15, 0.20]:
            y = ys(yv)
            parts.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{pl+pw}" y2="{y:.1f}" stroke="{"var(--muted-foreground)" if yv==0 else "var(--border)"}" stroke-opacity="{"0.55" if yv==0 else "1"}"/>')
            parts.append(f'<text x="{pl-5}" y="{y+3.5:.1f}" text-anchor="end" font-size="9.5" fill="var(--muted-foreground)" class="mono">{yv:+.2f}</text>')
        for ep in [1, 2, 3, 4]:
            parts.append(f'<text x="{xs(ep):.1f}" y="{pt+ph+15}" text-anchor="middle" font-size="9.5" fill="var(--muted-foreground)">Ep {ep}</text>')
        chart_c = {"tiny": "var(--chart-3)", "medium": "var(--chart-1)", "large": "var(--chart-2)"}
        for key in ("tiny", "medium", "large"):
            run = data["runs"][key]
            pts = [(xs(v["epoch"]), ys(v["true_gap"])) for v in run["vals"] if v["epoch"] >= 0.5]
            parts.append(f'<path d="{poly_path(pts)}" fill="none" stroke="{chart_c[key]}" stroke-width="2.2"/>')
            last = run["vals"][-1]
            parts.append(f'<circle cx="{xs(last["epoch"]):.1f}" cy="{ys(last["true_gap"]):.1f}" r="3.6" fill="{chart_c[key]}" stroke="var(--card)" stroke-width="1.4"/>')
        parts.append(f'<text x="{pl+5}" y="{pt+12}" font-size="9" font-weight="700" fill="var(--chart-2)">Ep3 갭: Large +0.183 · Med +0.094 · Tiny +0.059</text>')
        return f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:185px;display:block;">{"".join(parts)}</svg>'

    def mini_temp_svg() -> str:
        w, h = 330, 185
        pl, pr, pt, pb = 38, 22, 12, 26
        pw, ph = w - pl - pr, h - pt - pb
        temps = [0.0, 0.3, 0.7, 1.0, 1.3]
        tx = lambda i: pl + (i / 4.0) * pw
        ry = lambda v: pt + (1.0 - v / 55.0) * ph
        parts = []
        parts.append(f'<rect x="{tx(2)-10:.1f}" y="{pt}" width="{tx(3)-tx(2)+20:.1f}" height="{ph}" fill="var(--chart-2)" fill-opacity="0.10" rx="4"/>')
        for yv in [0, 15, 30, 45]:
            y = ry(yv)
            parts.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{pl+pw}" y2="{y:.1f}" stroke="var(--border)"/>')
            parts.append(f'<text x="{pl-5}" y="{y+3.5:.1f}" text-anchor="end" font-size="9.5" fill="var(--muted-foreground)" class="mono">{yv}%</text>')
        for i, t in enumerate(temps):
            parts.append(f'<text x="{tx(i):.1f}" y="{pt+ph+15}" text-anchor="middle" font-size="9.5" fill="var(--muted-foreground)" class="mono">T={t:.1f}</text>')
        chart_c = {"tiny": "var(--chart-3)", "medium": "var(--chart-1)", "large": "var(--chart-2)"}
        for key in ("tiny", "medium", "large"):
            rows = data["temps"][key]["summary"]
            pts = [(tx(i), ry(r["avg_rep4_rate"] * 100.0)) for i, r in enumerate(rows)]
            parts.append(f'<path d="{poly_path(pts)}" fill="none" stroke="{chart_c[key]}" stroke-width="2.2"/>')
            for px, py in pts:
                parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.4" fill="{chart_c[key]}" stroke="var(--card)" stroke-width="1.3"/>')
        parts.append(f'<text x="{tx(2.5):.1f}" y="{pt+12}" text-anchor="middle" font-size="9" font-weight="700" fill="var(--chart-2)">권장 T=0.7~1.0</text>')
        return f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:185px;display:block;">{"".join(parts)}</svg>'

    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Part 3 Exp 02 Dashboard</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: var(--font-sans, -apple-system, BlinkMacSystemFont, sans-serif); color: var(--foreground); }}
  .leg {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 11.5px; color: var(--muted-foreground); font-weight: 600; margin-bottom: 10px; }}
  .dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 5px; vertical-align: middle; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-bottom: 12px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: var(--radius, 10px); padding: 12px 14px; }}
  .kpi-l {{ font-size: 11px; color: var(--muted-foreground); font-weight: 600; }}
  .kpi-v {{ font-size: 18px; font-weight: 800; margin-top: 3px; font-family: var(--font-mono, ui-monospace, monospace); }}
  .kpi-s {{ font-size: 10.5px; color: var(--muted-foreground); margin-top: 2px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(310px, 1fr)); gap: 12px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: var(--radius, 10px); padding: 14px 16px; }}
  .ch {{ font-size: 13px; font-weight: 700; margin-bottom: 2px; color: var(--foreground); }}
  .cs {{ font-size: 11px; color: var(--muted-foreground); margin-bottom: 8px; }}
  .tbl-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11px; margin-top: 4px; }}
  th, td {{ padding: 6px 6px; border-bottom: 1px solid var(--border); text-align: right; white-space: nowrap; }}
  th:first-child, td:first-child {{ text-align: left; font-weight: 700; }}
  th {{ color: var(--muted-foreground); font-size: 10.5px; }}
  .mono {{ font-family: var(--font-mono, ui-monospace, monospace); }}
  .note {{ font-size: 11px; color: var(--muted-foreground); margin-top: 10px; line-height: 1.5; }}
</style>
</head>
<body>
  <div class="leg">
    <span><span class="dot" style="background:var(--chart-3)"></span>Tiny 8.95M (4ep)</span>
    <span><span class="dot" style="background:var(--chart-1)"></span>Medium 33.83M (4ep)</span>
    <span><span class="dot" style="background:var(--chart-2)"></span>Large 90.38M (3ep)</span>
    <span>동일 한국어 위키 BPE 32,768 · ctx=256 · Full Val 10.56M 타깃</span>
  </div>

  <div class="kpis">
    <div class="kpi">
      <div class="kpi-l">Tiny (8.95M · 4ep)</div>
      <div class="kpi-v" style="color:var(--chart-3)">1.2578 bpb</div>
      <div class="kpi-s">PPL 138.38 · best@98k</div>
    </div>
    <div class="kpi">
      <div class="kpi-l">Medium (33.83M · 4ep)</div>
      <div class="kpi-v" style="color:var(--chart-1)">1.1173 bpb</div>
      <div class="kpi-s">PPL 79.78 · best@102k</div>
    </div>
    <div class="kpi">
      <div class="kpi-l">Large (90.38M · 3ep)</div>
      <div class="kpi-v" style="color:var(--chart-2)">1.0588 bpb</div>
      <div class="kpi-s">PPL 63.42 · -21.1% vs Part2</div>
    </div>
    <div class="kpi">
      <div class="kpi-l">20-프롬프트 (CUDA T=0.8)</div>
      <div class="kpi-v">EOS 100%</div>
      <div class="kpi-s">Large rep4 2.65% (Tiny 12.64%)</div>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <div class="ch">1. 모델 크기별 검증 BPB 추이</div>
      <div class="cs">Large는 Ep 1.88만에 Medium 4에폭 최종 성능 돌파</div>
      {mini_scaling_svg()}
    </div>
    <div class="card">
      <div class="ch">2. 일반화 갭 (Est. Full Val − Train CE)</div>
      <div class="cs">동일 Ep 3에서 Large(+0.183)가 Tiny(+0.059)의 3.1배</div>
      {mini_gap_svg()}
    </div>
    <div class="card">
      <div class="ch">3. 온도별 4-gram 반복률 (3모델 × 5온도)</div>
      <div class="cs">T≤0.3은 전 모델 반복 붕괴(30~48%) · T=0.7~1.0 최적</div>
      {mini_temp_svg()}
    </div>
    <div class="card">
      <div class="ch">4. 핵심 지표 & best.pt vs last.pt 요약</div>
      <div class="cs">Full Val (51,501블록) · 20-프롬프트(CUDA) · Temp Sweep</div>
      <div class="tbl-wrap">
        <table>
          <thead>
            <tr><th>모델</th><th>best PPL</th><th>last PPL</th><th>EOS(20p)</th><th>rep4@0.7</th></tr>
          </thead>
          <tbody class="mono">
            <tr><td><span class="dot" style="background:var(--chart-3)"></span>Tiny</td><td>138.38</td><td>138.52</td><td>86.7%</td><td>17.48%</td></tr>
            <tr><td><span class="dot" style="background:var(--chart-1)"></span>Medium</td><td>79.78</td><td>79.78</td><td>96.7%</td><td>6.54%</td></tr>
            <tr><td><span class="dot" style="background:var(--chart-2)"></span>Large</td><td>63.42</td><td>63.47</td><td>100.0%</td><td>3.06%</td></tr>
          </tbody>
        </table>
      </div>
      <div class="note">
        • <b>best.pt 보호:</b> Tiny(@98k)·Large(@76k) 모두 마지막 스텝 반등 후 Full Val에서 best.pt가 last.pt 대비 우세.<br/>
        • <b>한계:</b> 90M에서 문장 유창성·종료율은 크게 개선되나, 고유명사·수치 사실 환각은 여전히 존재.
      </div>
    </div>
  </div>
</body>
</html>
"""


def render_png(html_path: Path, png_path: Path, width: int, height: int) -> None:
    cmd = [
        str(CHROME_BIN),
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--force-device-scale-factor=2",
        f"--window-size={width},{height}",
        f"--screenshot={png_path}",
        html_path.as_uri(),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_all()

    charts = [
        ("01_scaling_val_curves", build_chart1_scaling_curves(data)),
        ("02_scaling_law_params", build_chart2_scaling_law(data)),
        ("03_overfitting_gap_and_best_vs_last", build_chart3_overfitting(data)),
        ("04_temperature_sweep_3x5", build_chart4_temperature(data)),
    ]

    for stem, (html_str, w, h) in charts:
        html_path = OUT_DIR / f"{stem}.html"
        png_path = OUT_DIR / f"{stem}.png"
        html_path.write_text(html_str, encoding="utf-8")
        render_png(html_path, png_path, w, h)
        html_path.unlink()  # keep blog_assets clean with PNGs only
        print(f"[EXPORT] {png_path} ({w*2}x{h*2}px @2x)")

    DASHBOARD_HTML.write_text(build_dashboard_html(data), encoding="utf-8")
    print(f"[EXPORT] {DASHBOARD_HTML}")


if __name__ == "__main__":
    main()
