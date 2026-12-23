"""Export publication-ready 2x Retina PNG charts for the Part 3 blog post.

Reads real logs (`logs/tf_exp01/metrics.jsonl`), full validation report
(`reports/eval_tf_exp01_best.json`), and Part 2 baseline
(`reports/part2_baseline.json`), generates standalone light-theme SVG HTML
pages, and renders crisp 2x PNGs via headless Google Chrome into
`reports/blog_assets/`.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parents[1]
METRICS_PATH = EXP_DIR / "logs/tf_exp01/metrics.jsonl"
EVAL_PATH = EXP_DIR / "reports/eval_tf_exp01_best.json"
PART2_PATH = EXP_DIR / "reports/part2_baseline.json"
OUT_DIR = EXP_DIR / "reports/blog_assets"
CHROME_BIN = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

STEPS_PER_EPOCH = 25579
MAX_STEPS = 102316


def load_data() -> dict:
    rows = [
        json.loads(line)
        for line in METRICS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    trains = [r for r in rows if r["event"] == "train"]
    vals = [r for r in rows if r["event"] == "val"]
    eval_full = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    part2 = json.loads(PART2_PATH.read_text(encoding="utf-8"))

    train_pts = []
    win = 11
    for i, r in enumerate(trains):
        lo = max(0, i - win // 2)
        hi = min(len(trains), i + win // 2 + 1)
        ema = sum(trains[j]["train_ce_loss"] for j in range(lo, hi)) / (hi - lo)
        train_pts.append(
            {
                "step": r["step"],
                "epoch": round(r["epoch"], 3),
                "ce": round(r["train_ce_loss"], 4),
                "ce_ma": round(ema, 4),
                "lr": r["lr"],
                "grad": round(r["grad_norm"], 3),
                "min": round(r["elapsed_sec"] / 60.0, 1),
            }
        )

    val_pts = [
        {
            "step": r["step"],
            "epoch": round(r["step"] / STEPS_PER_EPOCH, 3),
            "ce": round(r["val_ce_loss"], 4),
            "ppl": round(r["val_ppl"], 2),
            "bpb": round(r["val_bpb"], 4),
            "min": round(r["elapsed_sec"] / 60.0, 1),
        }
        for r in vals
    ]

    return {
        "train": train_pts,
        "val": val_pts,
        "full_val": {
            "step": eval_full["checkpoint_step"],
            "ce": round(eval_full["metrics"]["ce_loss"], 4),
            "ppl": round(eval_full["metrics"]["ppl"], 2),
            "bpb": round(eval_full["metrics"]["bpb"], 4),
            "targets": eval_full["metrics"]["evaluated_valid_targets"],
        },
        "part2": {
            "bpb": round(part2["full_validation"]["bpb"], 4),
            "ppl": round(part2["full_validation"]["ppl"], 2),
            "loss": round(part2["full_validation"]["loss"], 4),
        },
    }


def poly_path(pts: list[tuple[float, float]]) -> str:
    if not pts:
        return ""
    return " ".join(
        f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts)
    )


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
    padding: 26px 30px 22px 30px;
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
    margin-top: 10px;
    margin-bottom: 4px;
  }}
  .leg-item {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-weight: 500;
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
  .two-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 20px;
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
    margin-bottom: 8px;
  }}
</style>
</head>
<body>{body}</body>
</html>
"""


def build_ce_chart(data: dict) -> tuple[str, int, int]:
    W, H = 960, 520
    sw, sh = 900, 345
    pl, pr, pt, pb = 52, 24, 20, 34
    pw, ph = sw - pl - pr, sh - pt - pb
    y_min, y_max = 3.8, 7.2

    xs = lambda s: pl + (s / MAX_STEPS) * pw
    ys = lambda v: pt + (1.0 - (v - y_min) / (y_max - y_min)) * ph

    elems = []
    # Grid
    for yv in [4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0]:
        y = ys(yv)
        elems.append(f'<line x1="{pl}" x2="{sw-pr}" y1="{y:.1f}" y2="{y:.1f}" stroke="#e2e8f0" stroke-dasharray="3 3"/>')
        elems.append(f'<text x="{pl-10}" y="{y+4:.1f}" text-anchor="end" font-size="11.5" fill="#64748b" class="mono">{yv:.1f}</text>')

    # Epochs
    for ep in range(1, 5):
        sx = xs(min(ep * STEPS_PER_EPOCH, MAX_STEPS))
        elems.append(f'<line x1="{sx:.1f}" x2="{sx:.1f}" y1="{pt}" y2="{sh-pb}" stroke="#cbd5e1" stroke-dasharray="4 4"/>')
        elems.append(f'<text x="{sx-5:.1f}" y="{pt+13}" text-anchor="end" font-size="11" fill="#64748b" class="mono">Epoch {ep}</text>')

    # X labels
    for xv, lbl in [(0, "0"), (25579, "25.6k (1ep)"), (51158, "51.2k (2ep)"), (76737, "76.7k (3ep)"), (102316, "102.3k (4ep)")]:
        anchor = "start" if xv == 0 else ("end" if xv == MAX_STEPS else "middle")
        elems.append(f'<text x="{xs(xv):.1f}" y="{sh-10}" text-anchor="{anchor}" font-size="11.5" fill="#475569" class="mono">{lbl}</text>')

    # Series
    tr = [d for d in data["train"] if d["step"] >= 400]
    raw_pts = [(xs(d["step"]), ys(max(y_min, min(y_max, d["ce"])))) for d in tr]
    ma_pts = [(xs(d["step"]), ys(max(y_min, min(y_max, d["ce_ma"])))) for d in tr]
    val_pts = [(xs(d["step"]), ys(max(y_min, min(y_max, d["ce"])))) for d in data["val"]]

    elems.append(f'<path d="{poly_path(raw_pts)}" fill="none" stroke="#93c5fd" stroke-width="1.1" opacity="0.55"/>')
    elems.append(f'<path d="{poly_path(ma_pts)}" fill="none" stroke="#2563eb" stroke-width="2.4"/>')
    elems.append(f'<path d="{poly_path(val_pts)}" fill="none" stroke="#0d9488" stroke-width="2.8"/>')

    # Epoch dots on Val curve
    for ep_step in [26000, 52000, 76000]:
        v = min(data["val"], key=lambda r: abs(r["step"] - ep_step))
        cx, cy = xs(v["step"]), ys(v["ce"])
        elems.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.2" fill="#0d9488" stroke="#ffffff" stroke-width="1.5"/>')
        elems.append(f'<text x="{cx:.1f}" y="{cy+18:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="#0f766e" class="mono">{v["ce"]:.3f}</text>')

    # Full Val dot
    fx, fy = xs(data["full_val"]["step"]), ys(data["full_val"]["ce"])
    elems.append(f'<circle cx="{fx:.1f}" cy="{fy:.1f}" r="6" fill="#7c3aed" stroke="#ffffff" stroke-width="2"/>')
    elems.append(
        f'<rect x="{fx-164:.1f}" y="{fy-36:.1f}" width="156" height="24" rx="6" fill="#f5f3ff" stroke="#c4b5fd"/>'
        f'<text x="{fx-86:.1f}" y="{fy-20:.1f}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#6d28d9" class="mono">Full Val CE: {data["full_val"]["ce"]:.4f}</text>'
    )

    body = f"""
    <div class="frame">
      <div>
        <div class="head">
          <div>
            <div class="title">Part 3 ModernGPT (33.8M) 4에폭 학습 곡선 — Train CE vs Val CE</div>
            <div class="subtitle">한국어 위키백과 172M 토큰 · BPE 32,768 · 문맥 256 · GCP 서울 L4 (bf16 + torch.compile)</div>
          </div>
          <div class="pill">4 epochs · 2h 23m</div>
        </div>
        <div class="legend">
          <span class="leg-item"><span class="sw" style="background:#93c5fd"></span>Train CE (스텝 원본)</span>
          <span class="leg-item"><span class="sw" style="background:#2563eb"></span>Train CE (이동평균)</span>
          <span class="leg-item"><span class="sw" style="background:#0d9488"></span>Val CE (고정 500블록: 5.718 → 4.248)</span>
          <span class="leg-item"><span class="sw dot" style="background:#7c3aed"></span>Full Val CE (전체 51,501블록: 4.3793 · PPL 79.78)</span>
        </div>
      </div>
      <svg width="{sw}" height="{sh}" viewBox="0 0 {sw} {sh}">{"".join(elems)}</svg>
      <div class="foot">
        <span>순수 Cross-Entropy 기준 (학습 시 z-loss=1e-4 별도 분리) · 과적합 없이 4에폭 전 구간 매 검증 신기록</span>
        <span class="mono">geuni.me · part3/exp01</span>
      </div>
    </div>
    """
    return wrap_html("Train vs Val CE Curve", W, H, body), W, H


def build_bpb_chart(data: dict) -> tuple[str, int, int]:
    W, H = 960, 520
    sw, sh = 900, 345
    pl, pr, pt, pb = 54, 24, 20, 34
    pw, ph = sw - pl - pr, sh - pt - pb
    y_min, y_max = 1.00, 1.52

    xs = lambda s: pl + (s / MAX_STEPS) * pw
    ys = lambda v: pt + (1.0 - (v - y_min) / (y_max - y_min)) * ph

    elems = []
    for yv in [1.0, 1.1, 1.2, 1.3, 1.4, 1.5]:
        y = ys(yv)
        elems.append(f'<line x1="{pl}" x2="{sw-pr}" y1="{y:.1f}" y2="{y:.1f}" stroke="#e2e8f0" stroke-dasharray="3 3"/>')
        elems.append(f'<text x="{pl-10}" y="{y+4:.1f}" text-anchor="end" font-size="11.5" fill="#64748b" class="mono">{yv:.1f}</text>')

    for ep in range(1, 5):
        sx = xs(min(ep * STEPS_PER_EPOCH, MAX_STEPS))
        elems.append(f'<line x1="{sx:.1f}" x2="{sx:.1f}" y1="{pt}" y2="{sh-pb}" stroke="#cbd5e1" stroke-dasharray="4 4"/>')
        elems.append(f'<text x="{sx-5:.1f}" y="{pt+13}" text-anchor="end" font-size="11" fill="#64748b" class="mono">Epoch {ep}</text>')

    for xv, lbl in [(0, "0"), (25579, "25.6k (1ep)"), (51158, "51.2k (2ep)"), (76737, "76.7k (3ep)"), (102316, "102.3k (4ep)")]:
        anchor = "start" if xv == 0 else ("end" if xv == MAX_STEPS else "middle")
        elems.append(f'<text x="{xs(xv):.1f}" y="{sh-10}" text-anchor="{anchor}" font-size="11.5" fill="#475569" class="mono">{lbl}</text>')

    # Shaded advantage region below Part 2 baseline
    p2_y = ys(data["part2"]["bpb"])
    below_pts = [(xs(d["step"]), ys(d["bpb"])) for d in data["val"] if d["bpb"] <= data["part2"]["bpb"]]
    if below_pts:
        area = f"M{below_pts[0][0]:.1f},{p2_y:.1f} " + " ".join(f"L{x:.1f},{y:.1f}" for x, y in below_pts) + f" L{below_pts[-1][0]:.1f},{p2_y:.1f} Z"
        elems.append(f'<path d="{area}" fill="#10b981" opacity="0.10"/>')

    # Part 2 baseline line
    elems.append(f'<line x1="{pl}" x2="{sw-pr}" y1="{p2_y:.1f}" y2="{p2_y:.1f}" stroke="#dc2626" stroke-width="2.2" stroke-dasharray="7 5"/>')
    elems.append(
        f'<rect x="{pl+120}" y="{p2_y-30:.1f}" width="340" height="23" rx="6" fill="#fef2f2" stroke="#fecaca"/>'
        f'<text x="{pl+290}" y="{p2_y-14:.1f}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#b91c1c" class="mono">Part 2 Kiwi NPLM (4.07ep, OOV 제외): 1.3417 bpb</text>'
    )

    # Part 3 BPB curve
    bpb_pts = [(xs(d["step"]), ys(d["bpb"])) for d in data["val"]]
    elems.append(f'<path d="{poly_path(bpb_pts)}" fill="none" stroke="#d97706" stroke-width="3.0"/>')

    # Crossover annotation (~step 4000) — placed cleanly below the curve
    cx_cross = xs(4000)
    elems.append(f'<circle cx="{cx_cross:.1f}" cy="{p2_y:.1f}" r="5.5" fill="#d97706" stroke="#ffffff" stroke-width="2"/>')
    elems.append(
        f'<line x1="{cx_cross:.1f}" y1="{p2_y+6:.1f}" x2="{cx_cross+28:.1f}" y2="{p2_y+98:.1f}" stroke="#92400e" stroke-width="1.3" stroke-dasharray="3 2"/>'
        f'<rect x="{cx_cross+28:.1f}" y="{p2_y+90:.1f}" width="218" height="38" rx="7" fill="#fffbeb" stroke="#fcd34d"/>'
        f'<text x="{cx_cross+40:.1f}" y="{p2_y+106:.1f}" font-size="11.5" font-weight="700" fill="#92400e">학습 약 6분 (~0.16 에폭) 만에</text>'
        f'<text x="{cx_cross+40:.1f}" y="{p2_y+121:.1f}" font-size="11" fill="#92400e">Part 2 4에폭 기준선 돌파</text>'
    )

    # Full Val BPB marker
    fx, fy = xs(data["full_val"]["step"]), ys(data["full_val"]["bpb"])
    elems.append(f'<circle cx="{fx:.1f}" cy="{fy:.1f}" r="6.5" fill="#7c3aed" stroke="#ffffff" stroke-width="2"/>')
    elems.append(
        f'<rect x="{fx-215:.1f}" y="{fy-44:.1f}" width="206" height="36" rx="7" fill="#f5f3ff" stroke="#c4b5fd"/>'
        f'<text x="{fx-112:.1f}" y="{fy-28:.1f}" text-anchor="middle" font-size="12" font-weight="800" fill="#6d28d9" class="mono">Full Val BPB: 1.1173</text>'
        f'<text x="{fx-112:.1f}" y="{fy-14:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="#059669">Part 2 대비 -0.2244 (-16.7%)</text>'
    )

    body = f"""
    <div class="frame">
      <div>
        <div class="head">
          <div>
            <div class="title">공정 성능 비교 (BPB): Part 2 Kiwi NPLM vs Part 3 ModernGPT</div>
            <div class="subtitle">토크나이저가 달라도 원문 UTF-8 1바이트당 정보량(Bits Per Byte)으로 동일 기준 비교 · 낮을수록 우수</div>
          </div>
          <div class="pill" style="background:#ecfdf5;color:#047857;border-color:#a7f3d0">-16.7% BPB</div>
        </div>
        <div class="legend">
          <span class="leg-item"><span class="sw" style="background:#d97706"></span>Part 3 ModernGPT Val BPB (500블록: 1.459 → 1.084, OOV 0%)</span>
          <span class="leg-item"><span class="sw dot" style="background:#7c3aed"></span>Part 3 Full Val BPB (전체 10.56M 타깃: 1.1173)</span>
          <span class="leg-item" style="color:#b91c1c"><span class="sw dash" style="color:#dc2626"></span>Part 2 Kiwi NPLM (1.3417)</span>
        </div>
      </div>
      <svg width="{sw}" height="{sh}" viewBox="0 0 {sw} {sh}">{"".join(elems)}</svg>
      <div class="foot">
        <span>Part 2는 OOV 문단 ~37% 제외 후 1.3417 bpb · Part 3는 OOV 0% 전체 문단 평가에서 1.1173 bpb 달성</span>
        <span class="mono">geuni.me · part3/exp01</span>
      </div>
    </div>
    """
    return wrap_html("Val BPB vs Part 2 NPLM", W, H, body), W, H


def build_ppl_lr_chart(data: dict) -> tuple[str, int, int]:
    W, H = 960, 440
    sw, sh = 408, 238
    pl, pr, pt, pb = 44, 14, 14, 28
    pw, ph = sw - pl - pr, sh - pt - pb

    xs = lambda s: pl + (s / MAX_STEPS) * pw

    # Left: PPL
    y1_min, y1_max = 50.0, 330.0
    y1 = lambda v: pt + (1.0 - (v - y1_min) / (y1_max - y1_min)) * ph
    e1 = []
    for yv in [70, 100, 150, 200, 250, 300]:
        y = y1(yv)
        e1.append(f'<line x1="{pl}" x2="{sw-pr}" y1="{y:.1f}" y2="{y:.1f}" stroke="#e2e8f0" stroke-dasharray="3 3"/>')
        e1.append(f'<text x="{pl-8}" y="{y+3.5:.1f}" text-anchor="end" font-size="10.5" fill="#64748b" class="mono">{yv}</text>')
    for ep in range(1, 5):
        sx = xs(min(ep * STEPS_PER_EPOCH, MAX_STEPS))
        e1.append(f'<line x1="{sx:.1f}" x2="{sx:.1f}" y1="{pt}" y2="{sh-pb}" stroke="#cbd5e1" stroke-dasharray="3 3"/>')
        e1.append(f'<text x="{sx-3:.1f}" y="{pt+10}" text-anchor="end" font-size="10" fill="#64748b" class="mono">ep{ep}</text>')
    for xv, lbl in [(0, "0"), (51158, "51k"), (102316, "102k")]:
        anchor = "start" if xv == 0 else ("end" if xv == MAX_STEPS else "middle")
        e1.append(f'<text x="{xs(xv):.1f}" y="{sh-8}" text-anchor="{anchor}" font-size="10.5" fill="#475569" class="mono">{lbl}</text>')
    ppl_pts = [(xs(d["step"]), y1(max(y1_min, min(y1_max, d["ppl"])))) for d in data["val"]]
    e1.append(f'<path d="{poly_path(ppl_pts)}" fill="none" stroke="#e11d48" stroke-width="2.5"/>')
    fx, fy = xs(data["full_val"]["step"]), y1(data["full_val"]["ppl"])
    e1.append(f'<circle cx="{fx:.1f}" cy="{fy:.1f}" r="5" fill="#7c3aed" stroke="#ffffff" stroke-width="1.8"/>')
    e1.append(f'<text x="{fx-8:.1f}" y="{fy-10:.1f}" text-anchor="end" font-size="11" font-weight="700" fill="#6d28d9" class="mono">Full Val PPL: 79.78</text>')

    # Right: LR & Grad Norm
    y2_min, y2_max = 0.0, 0.0011
    y2 = lambda v: pt + (1.0 - (v - y2_min) / (y2_max - y2_min)) * ph
    yg = lambda v: pt + (1.0 - (v - 0.0) / 4.0) * ph
    e2 = []
    for yv in [0.0001, 0.0004, 0.0007, 0.0010]:
        y = y2(yv)
        e2.append(f'<line x1="{pl}" x2="{sw-pr}" y1="{y:.1f}" y2="{y:.1f}" stroke="#e2e8f0" stroke-dasharray="3 3"/>')
        e2.append(f'<text x="{pl-8}" y="{y+3.5:.1f}" text-anchor="end" font-size="10.5" fill="#64748b" class="mono">{yv*1e4:.0f}e-4</text>')
    for ep in range(1, 5):
        sx = xs(min(ep * STEPS_PER_EPOCH, MAX_STEPS))
        e2.append(f'<line x1="{sx:.1f}" x2="{sx:.1f}" y1="{pt}" y2="{sh-pb}" stroke="#cbd5e1" stroke-dasharray="3 3"/>')
        e2.append(f'<text x="{sx-3:.1f}" y="{pt+10}" text-anchor="end" font-size="10" fill="#64748b" class="mono">ep{ep}</text>')
    for xv, lbl in [(0, "0"), (51158, "51k"), (102316, "102k")]:
        anchor = "start" if xv == 0 else ("end" if xv == MAX_STEPS else "middle")
        e2.append(f'<text x="{xs(xv):.1f}" y="{sh-8}" text-anchor="{anchor}" font-size="10.5" fill="#475569" class="mono">{lbl}</text>')
    tr_sub = data["train"][::4] + [data["train"][-1]]
    grad_pts = [(xs(d["step"]), yg(max(0.0, min(4.0, d["grad"])))) for d in tr_sub if d["step"] >= 400]
    lr_pts = [(xs(d["step"]), y2(d["lr"])) for d in tr_sub]
    e2.append(f'<path d="{poly_path(grad_pts)}" fill="none" stroke="#a855f7" stroke-width="1.3" opacity="0.65"/>')
    e2.append(f'<path d="{poly_path(lr_pts)}" fill="none" stroke="#2563eb" stroke-width="2.4"/>')

    body = f"""
    <div class="frame">
      <div class="head">
        <div>
          <div class="title">Part 3 학습 안정성 지표 — Val PPL &amp; 스케줄러 / Gradient Norm</div>
          <div class="subtitle">NaN/발산 0회 · QK-Norm + z-loss + Grad Clipping(1.0) 조합으로 안정 수렴</div>
        </div>
        <div class="pill">NaN/Spike: 0</div>
      </div>
      <div class="two-grid">
        <div class="subpanel">
          <div class="sub-h">Validation Perplexity (BPE 32k 기준)</div>
          <div class="sub-s">500블록: 304.2 → 70.0 · 전체 Val: 79.78</div>
          <svg width="{sw}" height="{sh}" viewBox="0 0 {sw} {sh}">{"".join(e1)}</svg>
        </div>
        <div class="subpanel">
          <div class="sub-h">Learning Rate &amp; Gradient Norm</div>
          <div class="sub-s"><span style="color:#2563eb">■</span> Cosine LR (1e-3→1e-4) · <span style="color:#a855f7">■</span> Grad Norm (0~4 스케일)</div>
          <svg width="{sw}" height="{sh}" viewBox="0 0 {sw} {sh}">{"".join(e2)}</svg>
        </div>
      </div>
      <div class="foot">
        <span>AdamW (β1=0.9, β2=0.95, wd=0.1, 2D 투영 행렬만 감쇠) · Warmup 1,000 스텝</span>
        <span class="mono">geuni.me · part3/exp01</span>
      </div>
    </div>
    """
    return wrap_html("Val PPL & LR Schedule", W, H, body), W, H


def render_png(html: str, width: int, height: int, stem: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    html_path = OUT_DIR / f"{stem}.html"
    png_path = OUT_DIR / f"{stem}.png"
    html_path.write_text(html, encoding="utf-8")
    subprocess.run(
        [
            str(CHROME_BIN),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--hide-scrollbars",
            "--force-device-scale-factor=2",
            f"--window-size={width},{height}",
            f"--screenshot={png_path}",
            html_path.as_uri(),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    html_path.unlink(missing_ok=True)
    return png_path


def main() -> None:
    data = load_data()
    for stem, builder in [
        ("01_train_val_ce_curve", build_ce_chart),
        ("02_val_bpb_vs_part2_nplm", build_bpb_chart),
        ("03_ppl_and_lr_schedule", build_ppl_lr_chart),
    ]:
        html, w, h = builder(data)
        out = render_png(html, w, h, stem)
        print(f"Exported {out} ({out.stat().st_size:,} bytes, {w*2}x{h*2}px)")


if __name__ == "__main__":
    main()
