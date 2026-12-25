"""Export publication-ready 2x Retina PNG charts & dashboard HTML for Part 3 Exp 03.

Reads:
  - reports/exp03_induction_head.json
  - reports/exp03_context_rope.json
  - reports/exp03_decoding_rescue.json
  - reports/exp03_grokking.json

Outputs:
  - reports/blog_assets/01_induction_heads_and_icl.png
  - reports/blog_assets/02_context_position_and_rope_cliff.png
  - reports/blog_assets/03_decoding_rescue_rep_penalty.png
  - reports/blog_assets/04_grokking_phase_transition.png
  - reports/exp03_dashboard.html
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

EXP03_DIR = Path(__file__).resolve().parents[1]
REP_DIR = EXP03_DIR / "reports"
OUT_DIR = REP_DIR / "blog_assets"
DASHBOARD_HTML = REP_DIR / "exp03_dashboard.html"
CHROME_BIN = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

COLORS = {
    "tiny": "#f59e0b",
    "medium": "#2563eb",
    "large": "#059669",
    "red": "#dc2626",
    "purple": "#7c3aed",
    "slate": "#475569",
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
    width: {width}px; height: {height}px; overflow: hidden;
    background: #ffffff; color: #0f172a;
    font-family: -apple-system, BlinkMacSystemFont, "Apple SD Gothic Neo", "Pretendard", "Noto Sans KR", sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .frame {{
    width: {width}px; height: {height}px;
    padding: 24px 28px 18px 28px;
    display: flex; flex-direction: column; justify-content: space-between;
    background: #ffffff;
  }}
  .head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 14px; }}
  .title {{ font-size: 19.5px; font-weight: 800; letter-spacing: -0.025em; color: #0f172a; margin-bottom: 3px; }}
  .subtitle {{ font-size: 12.5px; color: #475569; }}
  .pill {{
    font-size: 11.5px; font-weight: 700; padding: 5px 11px; border-radius: 999px;
    background: #f1f5f9; color: #0f172a; border: 1px solid #e2e8f0;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; white-space: nowrap;
  }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 11.5px; color: #334155; margin-top: 7px; }}
  .leg-item {{ display: inline-flex; align-items: center; gap: 6px; font-weight: 600; }}
  .sw {{ width: 15px; height: 3px; border-radius: 2px; display: inline-block; }}
  .sw.dash {{ height: 0; border-top: 2.5px dashed currentColor; }}
  .two-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; flex: 1; margin: 10px 0 6px 0; }}
  .subpanel {{
    border: 1px solid #e2e8f0; border-radius: 12px; padding: 13px 15px 10px 15px;
    background: #fafcff; display: flex; flex-direction: column;
  }}
  .sub-h {{ font-size: 13.5px; font-weight: 700; color: #0f172a; margin-bottom: 2px; }}
  .sub-s {{ font-size: 11px; color: #64748b; margin-bottom: 6px; }}
  .foot {{
    font-size: 10.8px; color: #64748b; display: flex; justify-content: space-between;
    border-top: 1px solid #f1f5f9; padding-top: 7px;
  }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
</style>
</head>
<body>{body}</body>
</html>
"""


def heat_color(val: float) -> str:
    """Map [0, 0.85] -> crisp white-to-emerald scale."""
    t = max(0.0, min(1.0, val / 0.82))
    r = int(248 - t * (248 - 5))
    g = int(250 - t * (250 - 150))
    b = int(252 - t * (252 - 105))
    return f"rgb({r},{g},{b})"


def build_chart1_induction(a1: dict) -> tuple[str, int, int]:
    W, H = 960, 520
    lw, lh = 418, 305

    # Left panel: Large (14 layers x 10 heads) Induction Score Heatmap
    mat = a1["large"]["induction_matrix"]  # 14 x 10
    n_l, n_h = len(mat), len(mat[0])
    pl, pt = 44, 20
    cw = (lw - pl - 14) / n_h
    ch = (lh - pt - 36) / n_l

    svg_l = []
    for h in range(n_h):
        cx = pl + h * cw + cw / 2
        svg_l.append(f'<text x="{cx:.1f}" y="{pt-6}" text-anchor="middle" font-size="10" fill="#475569" class="mono">H{h}</text>')
    for l in range(n_l):
        cy = pt + l * ch + ch / 2 + 3.5
        svg_l.append(f'<text x="{pl-6}" y="{cy:.1f}" text-anchor="end" font-size="9.5" fill="#475569" class="mono">L{l}</text>')
        for h in range(n_h):
            v = mat[l][h]
            x = pl + h * cw
            y = pt + l * ch
            fill = heat_color(v)
            stroke = "#064e3b" if v >= 0.50 else "#e2e8f0"
            sw = 1.4 if v >= 0.50 else 0.5
            svg_l.append(f'<rect x="{x+0.8:.1f}" y="{y+0.8:.1f}" width="{cw-1.6:.1f}" height="{ch-1.6:.1f}" rx="2.5" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
            if v >= 0.30:
                tc = "#ffffff" if v >= 0.45 else "#065f46"
                svg_l.append(f'<text x="{x+cw/2:.1f}" y="{y+ch/2+3:.1f}" text-anchor="middle" font-size="8.5" font-weight="800" fill="{tc}" class="mono">{v:.2f}</text>')
    svg_l.append(f'<text x="{pl+(lw-pl-14)/2:.1f}" y="{lh-8}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#334155">Head Index (표시된 숫자 = 점수 ≥ 0.30 인덕션 헤드 9개)</text>')

    # Right panel: Top = Copy accuracy & induction head count bars; Bottom = Korean ICL Natural vs Counterfactual
    svg_r = []
    keys = ["tiny", "medium", "large"]
    labels = ["Tiny (8.95M)", "Medium (33.8M)", "Large (90.4M)"]
    # Section 1: Random sequence copy accuracy (y: 12..145)
    svg_r.append('<text x="6" y="16" font-size="11.5" font-weight="800" fill="#0f172a">① 무작위 32토큰 2회 반복 복사 정확도 & 인덕션 헤드 수</text>')
    bx0, bw = 102, 165
    for idx, (k, lbl) in enumerate(zip(keys, labels)):
        y = 32 + idx * 36
        acc = a1[k]["random_copy"]["half2_acc"] * 100.0
        n_hd = a1[k]["num_strong_induction_heads_gt_03"]
        top_sc = a1[k]["top_induction_heads"][0]["score"]
        c = COLORS[k]
        svg_r.append(f'<text x="{bx0-8}" y="{y+15}" text-anchor="end" font-size="11" font-weight="700" fill="{c}">{lbl}</text>')
        svg_r.append(f'<rect x="{bx0}" y="{y}" width="{bw}" height="22" rx="4" fill="#f1f5f9"/>')
        w_bar = (acc / 45.0) * bw
        svg_r.append(f'<rect x="{bx0}" y="{y}" width="{w_bar:.1f}" height="22" rx="4" fill="{c}" fill-opacity="0.88"/>')
        svg_r.append(f'<text x="{bx0+w_bar+6:.1f}" y="{y+15}" font-size="10.5" font-weight="700" fill="#0f172a" class="mono">{acc:.1f}% (헤드 {n_hd}개, max {top_sc:.2f})</text>')

    # Section 2: Korean Natural vs Counterfactual Capital ICL (y: 162..295)
    svg_r.append('<line x1="4" y1="152" x2="410" y2="152" stroke="#e2e8f0"/>')
    svg_r.append('<text x="6" y="172" font-size="11.5" font-weight="800" fill="#0f172a">② 한국어 문맥 복사 vs 사전학습 기억 충돌 (90M 한계)</text>')
    svg_r.append('<text x="6" y="187" font-size="10" fill="#64748b">"한국의 수도는 서울/부산이다 ... 한국의 수도는 [?]" 다음 토큰 확률</text>')
    for idx, (k, lbl) in enumerate(zip(keys, labels)):
        y = 202 + idx * 32
        kr_nat = next(x for x in a1[k]["korean_icl"] if x["id"] == "natural_capitals")
        kr_cf = next(x for x in a1[k]["korean_icl"] if x["id"] == "counterfactual_capital")
        p_nat = kr_nat["expected_first_tok_prob"] * 100.0
        p_cf = kr_cf["expected_first_tok_prob"] * 100.0
        c = COLORS[k]
        svg_r.append(f'<text x="{bx0-8}" y="{y+14}" text-anchor="end" font-size="10.5" font-weight="700" fill="{c}">{k.upper()}</text>')
        w1 = (p_nat / 25.0) * 185
        w2 = (p_cf / 25.0) * 185
        svg_r.append(f'<rect x="{bx0}" y="{y}" width="{max(3, w1):.1f}" height="10" rx="2" fill="{c}"/>')
        svg_r.append(f'<text x="{bx0+max(3,w1)+5:.1f}" y="{y+9}" font-size="9.5" fill="#0f172a" class="mono">자연(서울) {p_nat:.1f}%</text>')
        svg_r.append(f'<rect x="{bx0}" y="{y+12}" width="{max(3, w2):.1f}" height="10" rx="2" fill="#dc2626" fill-opacity="0.75"/>')
        svg_r.append(f'<text x="{bx0+max(3,w2)+5:.1f}" y="{y+21}" font-size="9.5" fill="#b91c1c" class="mono">반사실(부산) {p_cf:.1f}% (Large top1=서울 15.6%)</text>' if k == "large" else f'<text x="{bx0+max(3,w2)+5:.1f}" y="{y+21}" font-size="9.5" fill="#b91c1c" class="mono">반사실(부산) {p_cf:.1f}%</text>')

    body = f"""
    <div class="frame">
      <div>
        <div class="head">
          <div>
            <div class="title">실험 A1 — 인덕션 헤드(Induction Head) 출현 & 인컨텍스트 러닝 실측</div>
            <div class="subtitle">우리가 학습시킨 한국어 GPT 내부 중간층(L5~L7)에 이전 패턴을 찾아 복사하는 인덕션 헤드가 자발적으로 형성됨</div>
          </div>
          <div class="pill">Large 인덕션 헤드 9개 (max 0.795)</div>
        </div>
      </div>
      <div class="two-grid">
        <div class="subpanel">
          <div class="sub-h">Large (14L × 10H) 전 헤드 Induction Score 히트맵</div>
          <div class="sub-s">Olsson et al. (2022) 표준 지표: 2회차 등장 토큰이 1회차 직후 토큰을 쳐다보는 평균 어텐션</div>
          <svg width="{lw}" height="{lh}" viewBox="0 0 {lw} {lh}">{"".join(svg_l)}</svg>
        </div>
        <div class="subpanel">
          <div class="sub-h">모델 크기별 문맥 복사 능력 & 사전학습 기억과의 경쟁</div>
          <div class="sub-s">무작위 토큰 복사는 23.2% → 34.1% 급성장, 단 반사실 ICL은 90M에서 사전학습 기억(서울)이 아직 우세</div>
          <svg width="{lw}" height="{lh}" viewBox="0 0 {lw} {lh}">{"".join(svg_r)}</svg>
        </div>
      </div>
      <div class="foot">
        <span>무작위 32토큰 1회차→2회차 손실 낙폭: Tiny -6.16 CE · Medium -7.34 CE · Large -7.79 CE (단순 우연 정확도 0.003%)</span>
        <span class="mono">hong-labs · part3/03_exp-mech-interp-and-decoding</span>
      </div>
    </div>
    """
    return wrap_html("Exp03 Induction Heads", W, H, body), W, H


def build_chart2_context_rope(a2: dict) -> tuple[str, int, int]:
    W, H = 960, 520
    lw, lh = 418, 295
    pl, pr, pt, pb = 50, 18, 16, 38
    pw, ph = lw - pl - pr, lh - pt - pb

    # Left panel: pos 0..255 binned by 8 (256 continuous paragraphs)
    lx = lambda p: pl + (p / 256.0) * pw
    ly = lambda v: pt + (1.0 - (v - 3.9) / (6.3 - 3.9)) * ph
    svg_l = []
    for yv in [4.0, 4.5, 5.0, 5.5, 6.0]:
        y = ly(yv)
        svg_l.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{pl+pw}" y2="{y:.1f}" stroke="#e2e8f0"/>')
        svg_l.append(f'<text x="{pl-8}" y="{y+4:.1f}" text-anchor="end" font-size="10.5" fill="#64748b" class="mono">{yv:.1f}</text>')
    for xp in [0, 64, 128, 192, 256]:
        x = lx(xp)
        svg_l.append(f'<line x1="{x:.1f}" y1="{pt}" x2="{x:.1f}" y2="{pt+ph}" stroke="#f1f5f9"/>')
        svg_l.append(f'<text x="{x:.1f}" y="{pt+ph+18}" text-anchor="middle" font-size="10.5" fill="#475569" class="mono">{xp}</text>')

    # Part 2 NPLM 8-token horizon
    x8 = lx(8)
    svg_l.append(f'<line x1="{x8:.1f}" y1="{pt}" x2="{x8:.1f}" y2="{pt+ph}" stroke="#dc2626" stroke-width="1.4" stroke-dasharray="4,3"/>')
    svg_l.append(f'<text x="{x8+5:.1f}" y="{pt+14}" font-size="9.5" font-weight="700" fill="#dc2626">Part 2 NPLM 시야 한계 (pos=8)</text>')

    for k in ("tiny", "medium", "large"):
        bins = a2["models"][k]["pos_256_binned8"]
        pts = [(lx(b["pos_mid"]), ly(b["ce"])) for b in bins]
        svg_l.append(f'<path d="{poly_path(pts)}" fill="none" stroke="{COLORS[k]}" stroke-width="2.4" stroke-linejoin="round"/>')
        s = a2["models"][k]["summary_256"]
        end_x, end_y = pts[-1]
        dy = -14 if k == "tiny" else (-12 if k == "medium" else 15)
        svg_l.append(f'<rect x="{end_x-108:.1f}" y="{end_y+dy-10:.1f}" width="106" height="14" rx="3" fill="#ffffff" fill-opacity="0.88"/>')
        svg_l.append(f'<text x="{end_x-4:.1f}" y="{end_y+dy:.1f}" text-anchor="end" font-size="9.5" font-weight="700" fill="{COLORS[k]}" class="mono">{s["pos_128_255"]:.2f} ({-s["gain_pos8_to_255"]:.2f})</text>')

    svg_l.append(f'<text x="{pl+pw/2:.1f}" y="{lh-4}" text-anchor="middle" font-size="11" font-weight="700" fill="#334155">문단 내 토큰 위치 (0 → 255, 8토큰 구간 평균)</text>')
    svg_l.append(f'<text x="14" y="{pt+ph/2:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#334155" transform="rotate(-90 14 {pt+ph/2:.1f})">Validation CE Loss</text>')

    # Right panel: RoPE extrapolation 0..512 (78 continuous paragraphs >=513 tok)
    rx = lambda p: pl + (p / 512.0) * pw
    ry = lambda v: pt + (1.0 - (v - 3.5) / (16.0 - 3.5)) * ph
    svg_r = []
    # Highlight extrapolation zone > 256
    x256 = rx(256)
    svg_r.append(f'<rect x="{x256:.1f}" y="{pt}" width="{pl+pw-x256:.1f}" height="{ph}" fill="#fef2f2" fill-opacity="0.65"/>')
    for yv in [4, 6, 8, 10, 12, 14]:
        y = ry(yv)
        svg_r.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{pl+pw}" y2="{y:.1f}" stroke="#e2e8f0"/>')
        svg_r.append(f'<text x="{pl-8}" y="{y+4:.1f}" text-anchor="end" font-size="10.5" fill="#64748b" class="mono">{yv}</text>')
    for xp in [0, 128, 256, 384, 512]:
        x = rx(xp)
        svg_r.append(f'<text x="{x:.1f}" y="{pt+ph+18}" text-anchor="middle" font-size="10.5" fill="#475569" class="mono">{xp}</text>')

    svg_r.append(f'<line x1="{x256:.1f}" y1="{pt}" x2="{x256:.1f}" y2="{pt+ph}" stroke="#dc2626" stroke-width="1.8" stroke-dasharray="5,3"/>')
    svg_r.append(f'<rect x="{x256+4:.1f}" y="{pt+2:.1f}" width="166" height="16" rx="3" fill="#ffffff" fill-opacity="0.92" stroke="#fecaca"/>')
    svg_r.append(f'<text x="{x256+87:.1f}" y="{pt+13:.1f}" text-anchor="middle" font-size="9.5" font-weight="800" fill="#dc2626">학습 한계 ctx=256 (미학습 RoPE)</text>')

    for k in ("tiny", "medium", "large"):
        bins = a2["models"][k]["pos_512_binned8"]
        pts = [(rx(b["pos_mid"]), ry(min(15.2, b["ce"]))) for b in bins]
        svg_r.append(f'<path d="{poly_path(pts)}" fill="none" stroke="{COLORS[k]}" stroke-width="2.4" stroke-linejoin="round"/>')

    svg_r.append(f'<text x="{rx(505):.1f}" y="{ry(11.1):.1f}" text-anchor="end" font-size="9.8" font-weight="700" fill="{COLORS["tiny"]}" class="mono">Tiny 즉시 붕괴 (~13.3)</text>')
    svg_r.append(f'<text x="{rx(505):.1f}" y="{ry(9.7):.1f}" text-anchor="end" font-size="9.8" font-weight="700" fill="{COLORS["medium"]}" class="mono">Med/Large (~9.0)</text>')
    svg_r.append(f'<text x="{pl+pw/2:.1f}" y="{lh-4}" text-anchor="middle" font-size="11" font-weight="700" fill="#334155">연속 단일 문단 위치 (0 → 511, RoPE 동적 확장)</text>')
    svg_r.append(f'<text x="14" y="{pt+ph/2:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#334155" transform="rotate(-90 14 {pt+ph/2:.1f})">Validation CE Loss</text>')

    body = f"""
    <div class="frame">
      <div>
        <div class="head">
          <div>
            <div class="title">실험 A2 — 긴 문맥 활용력 (pos 0→255) & RoPE 학습 길이 초과 붕괴 (256→512)</div>
            <div class="subtitle">한국어 위키 val.bin 단일 연속 문단(256개 / 78개) 실측 · 문맥이 길수록 손실이 계속 줄지만, ctx=256을 넘으면 RoPE가 급격히 무너짐</div>
          </div>
          <div class="pill">Large 문맥 이득 -1.27 CE</div>
        </div>
        <div class="legend">
          <span class="leg-item"><span class="sw" style="background:{COLORS['tiny']}"></span>Tiny (8.95M)</span>
          <span class="leg-item"><span class="sw" style="background:{COLORS['medium']}"></span>Medium (33.83M)</span>
          <span class="leg-item"><span class="sw" style="background:{COLORS['large']}"></span>Large (90.38M)</span>
        </div>
      </div>
      <div class="two-grid">
        <div class="subpanel">
          <div class="sub-h">학습 범위 내 위치별 CE Loss (pos 0 → 255)</div>
          <div class="sub-s">Part 2(8토큰) 이후에도 문맥을 읽을수록 손실 지속 하강 (Large 5.43 → 4.17)</div>
          <svg width="{lw}" height="{lh}" viewBox="0 0 {lw} {lh}">{"".join(svg_l)}</svg>
        </div>
        <div class="subpanel">
          <div class="sub-h">RoPE 외삽 절벽 (pos 256 → 511, 가중치 고정)</div>
          <div class="sub-s">Tiny는 256 직후 즉시 폭발(13.3), Large는 ~300까지 버틴 뒤 붕괴 → YaRN/장문 추가학습 필요성 입증</div>
          <svg width="{lw}" height="{lh}" viewBox="0 0 {lw} {lh}">{"".join(svg_r)}</svg>
        </div>
      </div>
      <div class="foot">
        <span>pos [128..255] → [256..287] 변화: Tiny +2.84 CE (즉시 붕괴) vs Medium +0.28 CE vs Large +0.25 CE</span>
        <span class="mono">hong-labs · part3/03_exp-mech-interp-and-decoding</span>
      </div>
    </div>
    """
    return wrap_html("Exp03 Context and RoPE", W, H, body), W, H


def build_chart3_decoding(a3: dict) -> tuple[str, int, int]:
    W, H = 960, 520
    lw, lh = 418, 295
    pl, pr, pt, pb = 54, 34, 18, 40
    pw, ph = lw - pl - pr, lh - pt - pb

    # Left panel: T=0.3 rep_penalty sweep (1.00, 1.10, 1.20, 1.35) -> rep4 %
    pens = [1.00, 1.10, 1.20, 1.35]
    px_fn = lambda i: pl + (i / 3.0) * pw
    py_fn = lambda v: pt + (1.0 - v / 34.0) * ph
    svg_l = []
    for yv in [0, 5, 10, 15, 20, 25, 30]:
        y = py_fn(yv)
        svg_l.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{pl+pw}" y2="{y:.1f}" stroke="#e2e8f0"/>')
        svg_l.append(f'<text x="{pl-8}" y="{y+4:.1f}" text-anchor="end" font-size="10.5" fill="#64748b" class="mono">{yv}%</text>')
    for i, p in enumerate(pens):
        x = px_fn(i)
        svg_l.append(f'<text x="{x:.1f}" y="{pt+ph+18}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#334155" class="mono">rep={p:.2f}</text>')

    for m in ("medium", "large"):
        rows = a3["models"][m]["summary"][:4]
        pts = [(px_fn(i), py_fn(r["avg_rep4"] * 100.0)) for i, r in enumerate(rows)]
        svg_l.append(f'<path d="{poly_path(pts)}" fill="none" stroke="{COLORS[m]}" stroke-width="2.6"/>')
        for i, (x, y) in enumerate(pts):
            val = rows[i]["avg_rep4"] * 100.0
            svg_l.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.8" fill="{COLORS[m]}" stroke="#fff" stroke-width="1.6"/>')
            # Exact non-overlapping label placements
            if i == 0:
                dx, dy, anc = 8, (-8 if m == "medium" else 14), "start"
            elif i == 1:
                dx, dy, anc = 0, (16 if m == "medium" else -10), "middle"
            elif i == 2:
                dx, dy, anc = 0, (-10 if m == "medium" else 16), "middle"
            else:
                dx, dy, anc = -8, (-10 if m == "medium" else 4), "end"
            svg_l.append(f'<text x="{x+dx:.1f}" y="{y+dy:.1f}" text-anchor="{anc}" font-size="10" font-weight="700" fill="{COLORS[m]}" class="mono">{val:.1f}%</text>')

    svg_l.append(f'<text x="{pl+pw/2:.1f}" y="{lh-4}" text-anchor="middle" font-size="11" font-weight="700" fill="#334155">T=0.3, top_k=50 조건에서 Repetition Penalty 강도</text>')
    svg_l.append(f'<text x="14" y="{pt+ph/2:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#334155" transform="rotate(-90 14 {pt+ph/2:.1f})">4-gram 반복률 (rep4 %, 낮을수록 좋음)</text>')

    # Right panel: All 6 recipes for Large (EOS %, rep4 %, avg_tokens) horizontal grouped comparison
    svg_r = []
    l_rows = a3["models"]["large"]["summary"]
    short_names = [
        "T=0.3 rep=1.00",
        "T=0.3 rep=1.10",
        "T=0.3 rep=1.20",
        "T=0.3 rep=1.35 (단답화)",
        "T=0.7 top_p=0.90",
        "T=0.7 top_p=0.90 +1.10 ★",
    ]
    bx0, bw = 158, 162
    for idx, (r, sname) in enumerate(zip(l_rows, short_names)):
        y = 14 + idx * 45
        is_best = idx == 5
        if is_best:
            svg_r.append(f'<rect x="2" y="{y-4}" width="412" height="40" rx="6" fill="#ecfdf5" stroke="#a7f3d0"/>')
        svg_r.append(f'<text x="{bx0-8}" y="{y+14}" text-anchor="end" font-size="10.3" font-weight="{"800" if is_best else "600"}" fill="{"#047857" if is_best else "#334155"}">{sname}</text>')
        svg_r.append(f'<text x="{bx0-8}" y="{y+27}" text-anchor="end" font-size="9.5" fill="#64748b" class="mono">평균 {r["avg_tokens"]:.1f} tok</text>')

        # Bar 1: EOS %
        eos_p = r["eos_stop_rate"] * 100.0
        rep_p = r["avg_rep4"] * 100.0
        svg_r.append(f'<rect x="{bx0}" y="{y+2}" width="{(eos_p/100)*bw:.1f}" height="11" rx="2.5" fill="#059669" fill-opacity="0.82"/>')
        svg_r.append(f'<text x="{bx0+(eos_p/100)*bw+5:.1f}" y="{y+11}" font-size="9.5" font-weight="700" fill="#047857" class="mono">EOS {eos_p:.0f}%</text>')
        # Bar 2: rep4 % (scaled to 30% max = bw)
        rw = min(bw, (rep_p / 25.0) * bw)
        svg_r.append(f'<rect x="{bx0}" y="{y+16}" width="{max(2.5, rw):.1f}" height="11" rx="2.5" fill="#dc2626" fill-opacity="0.78"/>')
        svg_r.append(f'<text x="{bx0+max(2.5, rw)+5:.1f}" y="{y+25}" font-size="9.5" font-weight="700" fill="#b91c1c" class="mono">rep4 {rep_p:.2f}%</text>')

    body = f"""
    <div class="frame">
      <div>
        <div class="head">
          <div>
            <div class="title">실험 A3 — 저온 반복 붕괴 구제: Repetition Penalty & Nucleus (top_p)</div>
            <div class="subtitle">동일 10프롬프트×2시드(MPS) · T=0.3의 반복 루프(21~29%)가 페널티 하나로 0.1~1.4%까지 소멸, 단 1.35는 문장이 지나치게 짧아짐</div>
          </div>
          <div class="pill">T=0.7 top_p=0.9 + rep 1.1 ★</div>
        </div>
        <div class="legend">
          <span class="leg-item"><span class="sw" style="background:{COLORS['medium']}"></span>Medium (33.83M)</span>
          <span class="leg-item"><span class="sw" style="background:{COLORS['large']}"></span>Large (90.38M)</span>
        </div>
      </div>
      <div class="two-grid">
        <div class="subpanel">
          <div class="sub-h">T=0.3 반복률 감소 곡선 (rep_penalty 1.0 → 1.35)</div>
          <div class="sub-s">Large "청주, 청주, 청주..." 루프(rep4 91.5%) → rep=1.35에서 정상 문장(0.0%) 구제</div>
          <svg width="{lw}" height="{lh}" viewBox="0 0 {lw} {lh}">{"".join(svg_l)}</svg>
        </div>
        <div class="subpanel">
          <div class="sub-h">Large (90.38M) 6가지 디코딩 조합 종합 비교</div>
          <div class="sub-s">반복 억제(rep4) · 문장 종료(EOS) · 자연 길이(tok) 균형점 = T=0.7 top_p=0.90 rep=1.10</div>
          <svg width="{lw}" height="{lh}" viewBox="0 0 {lw} {lh}">{"".join(svg_r)}</svg>
        </div>
      </div>
      <div class="foot">
        <span>Medium도 T=0.7+top_p=0.90+rep=1.10에서 EOS 95% · rep4 1.25% · distinct2 93.6%로 동일하게 최적 균형 달성</span>
        <span class="mono">hong-labs · part3/03_exp-mech-interp-and-decoding</span>
      </div>
    </div>
    """
    return wrap_html("Exp03 Decoding Rescue", W, H, body), W, H


def build_chart4_grokking(a4: dict) -> tuple[str, int, int]:
    W, H = 960, 520
    lw, lh = 418, 295
    pl, pr, pt, pb = 50, 18, 18, 38
    pw, ph = lw - pl - pr, lh - pt - pb

    r1 = a4["runs"]["wd_1.0"]
    r0 = a4["runs"]["wd_0.0"]
    max_s = r1["max_steps"]

    lx_min, lx_max = 0.0, math.log10(max_s)
    xs = lambda s: pl + (math.log10(max(1, s)) - lx_min) / (lx_max - lx_min) * pw
    ay = lambda v: pt + (1.0 - v) * ph

    # Left panel: Accuracy curves (log step)
    svg_l = []
    for yv in [0.0, 0.25, 0.50, 0.75, 1.0]:
        y = ay(yv)
        svg_l.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{pl+pw}" y2="{y:.1f}" stroke="#e2e8f0"/>')
        svg_l.append(f'<text x="{pl-8}" y="{y+4:.1f}" text-anchor="end" font-size="10.5" fill="#64748b" class="mono">{int(yv*100)}%</text>')
    for p10 in [1, 10, 100, 1000, 10000]:
        if p10 > max_s:
            continue
        x = xs(p10)
        svg_l.append(f'<line x1="{x:.1f}" y1="{pt}" x2="{x:.1f}" y2="{pt+ph}" stroke="#f1f5f9"/>')
        svg_l.append(f'<text x="{x:.1f}" y="{pt+ph+18}" text-anchor="middle" font-size="10.5" fill="#475569" class="mono">{p10:,}</text>')

    # Plot wd=0.0 val_acc (gray dashed), wd=1.0 train_acc (blue), wd=1.0 val_acc (emerald)
    pts_tr1 = [(xs(h["step"]), ay(h["train_acc"])) for h in r1["history"]]
    pts_va1 = [(xs(h["step"]), ay(h["val_acc"])) for h in r1["history"]]
    pts_va0 = [(xs(h["step"]), ay(h["val_acc"])) for h in r0["history"]]

    svg_l.append(f'<path d="{poly_path(pts_va0)}" fill="none" stroke="#94a3b8" stroke-width="2" stroke-dasharray="5,3"/>')
    svg_l.append(f'<path d="{poly_path(pts_tr1)}" fill="none" stroke="{COLORS["medium"]}" stroke-width="2.4"/>')
    svg_l.append(f'<path d="{poly_path(pts_va1)}" fill="none" stroke="{COLORS["large"]}" stroke-width="2.8"/>')

    best1 = max(r1["history"], key=lambda x: x["val_acc"])
    best0 = max(r0["history"], key=lambda x: x["val_acc"])
    m1 = r1["milestones"]
    if m1["train_acc_99_step"]:
        sx = xs(m1["train_acc_99_step"])
        svg_l.append(f'<line x1="{sx:.1f}" y1="{pt}" x2="{sx:.1f}" y2="{pt+ph}" stroke="{COLORS["medium"]}" stroke-width="1" stroke-dasharray="3,2"/>')
        svg_l.append(f'<rect x="{sx+4:.1f}" y="{pt+34:.1f}" width="102" height="16" rx="3" fill="#eff6ff" stroke="#bfdbfe"/>')
        svg_l.append(f'<text x="{sx+55:.1f}" y="{pt+45:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="{COLORS["medium"]}" class="mono">암기 100% (@{m1["train_acc_99_step"]})</text>')
    if m1["val_acc_80_step"]:
        sx = xs(m1["val_acc_80_step"])
        svg_l.append(f'<circle cx="{sx:.1f}" cy="{ay(0.872):.1f}" r="4.2" fill="{COLORS["large"]}" stroke="#fff" stroke-width="1.4"/>')
    bx, by = xs(best1["step"]), ay(best1["val_acc"])
    svg_l.append(f'<circle cx="{bx:.1f}" cy="{by:.1f}" r="5.2" fill="{COLORS["large"]}" stroke="#fff" stroke-width="1.8"/>')
    # Place clean callout box in open middle-left area pointing to milestones
    svg_l.append(f'<rect x="{xs(110):.1f}" y="{ay(0.76):.1f}" width="144" height="36" rx="5" fill="#ecfdf5" stroke="#a7f3d0"/>')
    svg_l.append(f'<text x="{xs(110)+72:.1f}" y="{ay(0.76)+14:.1f}" text-anchor="middle" font-size="9.5" font-weight="800" fill="#047857" class="mono">80% 돌파: step {m1["val_acc_80_step"]}</text>')
    svg_l.append(f'<text x="{xs(110)+72:.1f}" y="{ay(0.76)+28:.1f}" text-anchor="middle" font-size="9.5" font-weight="800" fill="#047857" class="mono">최고 {best1["val_acc"]*100:.1f}% (@{best1["step"]})</text>')

    svg_l.append(f'<rect x="{pl+pw-158:.1f}" y="{ay(0.14):.1f}" width="154" height="16" rx="3" fill="#ffffff" fill-opacity="0.92"/>')
    svg_l.append(f'<text x="{pl+pw-6}" y="{ay(0.14)+11:.1f}" text-anchor="end" font-size="9.2" font-weight="700" fill="#64748b" class="mono">wd=0.0 최고 {best0["val_acc"]*100:.1f}% (무작위 3.2%)</text>')
    svg_l.append(f'<text x="{pl+pw/2:.1f}" y="{lh-4}" text-anchor="middle" font-size="11" font-weight="700" fill="#334155">학습 스텝 (로그 스케일)</text>')
    svg_l.append(f'<text x="14" y="{pt+ph/2:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#334155" transform="rotate(-90 14 {pt+ph/2:.1f})">정확도 (Accuracy %)</text>')

    # Right panel: Weight L2 Norm (0 to 320, showing 15.6x compression!)
    wn_min, wn_max = 0.0, 320.0
    wy = lambda v: pt + (1.0 - (v - wn_min) / (wn_max - wn_min)) * ph

    svg_r = []
    for yv in [0, 75, 150, 225, 300]:
        y = wy(yv)
        svg_r.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{pl+pw}" y2="{y:.1f}" stroke="#e2e8f0"/>')
        svg_r.append(f'<text x="{pl-8}" y="{y+4:.1f}" text-anchor="end" font-size="10.5" fill="#64748b" class="mono">{yv}</text>')
    for p10 in [1, 10, 100, 1000, 10000]:
        if p10 > max_s:
            continue
        x = xs(p10)
        svg_r.append(f'<text x="{x:.1f}" y="{pt+ph+18}" text-anchor="middle" font-size="10.5" fill="#475569" class="mono">{p10:,}</text>')

    pts_w0 = [(xs(h["step"]), wy(h["weight_norm"])) for h in r0["history"]]
    pts_w1 = [(xs(h["step"]), wy(h["weight_norm"])) for h in r1["history"]]
    svg_r.append(f'<path d="{poly_path(pts_w0)}" fill="none" stroke="#94a3b8" stroke-width="2.2" stroke-dasharray="5,3"/>')
    svg_r.append(f'<path d="{poly_path(pts_w1)}" fill="none" stroke="{COLORS["purple"]}" stroke-width="2.6"/>')

    svg_r.append(f'<text x="{pl+pw-12}" y="{wy(275):.1f}" text-anchor="end" font-size="9.8" font-weight="700" fill="#64748b" class="mono">wd=0.0: {r0["final"]["weight_norm"]:.1f} (암기 가중치 폭증)</text>')
    svg_r.append(f'<text x="{pl+pw-6}" y="{wy(45):.1f}" text-anchor="end" font-size="9.8" font-weight="800" fill="{COLORS["purple"]}" class="mono">wd=1.0: {best1["weight_norm"]:.1f} (15.6× 회로 압축)</text>')
    svg_r.append(f'<text x="{pl+pw/2:.1f}" y="{lh-4}" text-anchor="middle" font-size="11" font-weight="700" fill="#334155">학습 스텝 (로그 스케일)</text>')
    svg_r.append(f'<text x="14" y="{pt+ph/2:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#334155" transform="rotate(-90 14 {pt+ph/2:.1f})">모델 전체 L2 가중치 노름</text>')

    body = f"""
    <div class="frame">
      <div>
        <div class="head">
          <div>
            <div class="title">실험 A4 — 그로킹(Grokking) 직접 재현: (a + b) mod 31 암기 뒤 상전이</div>
            <div class="subtitle">961쌍 중 384쌍(40%)만 학습 · 2층 Transformer (104K 파라미터) · Weight Decay가 암기를 깨뜨리고 일반화 회로를 유도</div>
          </div>
          <div class="pill">wd=1.0 최고 Val {best1['val_acc']*100:.1f}%</div>
        </div>
        <div class="legend">
          <span class="leg-item"><span class="sw" style="background:{COLORS['medium']}"></span>Train Acc (wd=1.0)</span>
          <span class="leg-item"><span class="sw" style="background:{COLORS['large']}"></span>Val Acc (wd=1.0 · 그로킹 발생)</span>
          <span class="leg-item" style="color:#64748b"><span class="sw dash"></span>wd=0.0 대조군 (그로킹 실패)</span>
          <span class="leg-item"><span class="sw" style="background:{COLORS['purple']}"></span>L2 Weight Norm (wd=1.0)</span>
        </div>
      </div>
      <div class="two-grid">
        <div class="subpanel">
          <div class="sub-h">학습 정확도 vs 검증 정확도 (상전이 곡선)</div>
          <div class="sub-s">암기 100%(@{m1['train_acc_99_step']}) 후 긴 정체를 지나 step 3000에 87%, step 5400에 99.1% 달성</div>
          <svg width="{lw}" height="{lh}" viewBox="0 0 {lw} {lh}">{"".join(svg_l)}</svg>
        </div>
        <div class="subpanel">
          <div class="sub-h">왜 그로킹이 일어나는가? — L2 가중치 노름 압축</div>
          <div class="sub-s">Weight Decay가 덩치 큰 "암기 표"를 깎아내며 15.6배 작은 "일반화 회로"로 전환시킴</div>
          <svg width="{lw}" height="{lh}" viewBox="0 0 {lw} {lh}">{"".join(svg_r)}</svg>
        </div>
      </div>
      <div class="foot">
        <span>참고: 고정 lr(2e-3)로 8000스텝까지 진행 시 후반 슬링샷 진동(70%) 발생 → 실전 학습의 LR 감쇠·best.pt 필요성도 동시 확인</span>
        <span class="mono">hong-labs · part3/03_exp-mech-interp-and-decoding</span>
      </div>
    </div>
    """
    return wrap_html("Exp03 Grokking", W, H, body), W, H


def build_dashboard_html(a1: dict, a2: dict, a3: dict, a4: dict) -> str:
    """Theme-aware responsive 2x2 summary dashboard for T3 Code html_render."""
    # Mini SVG 1: Induction copy acc bars
    def svg_a1() -> str:
        w, h = 330, 170
        parts = []
        items = [
            ("Tiny 8.95M", a1["tiny"]["random_copy"]["half2_acc"] * 100, a1["tiny"]["num_strong_induction_heads_gt_03"], "var(--chart-3)"),
            ("Medium 33.8M", a1["medium"]["random_copy"]["half2_acc"] * 100, a1["medium"]["num_strong_induction_heads_gt_03"], "var(--chart-1)"),
            ("Large 90.4M", a1["large"]["random_copy"]["half2_acc"] * 100, a1["large"]["num_strong_induction_heads_gt_03"], "var(--chart-2)"),
        ]
        for i, (lbl, acc, nh, c) in enumerate(items):
            y = 14 + i * 44
            parts.append(f'<text x="4" y="{y+11}" font-size="10.5" font-weight="700" fill="{c}">{lbl}</text>')
            parts.append(f'<text x="326" y="{y+11}" text-anchor="end" font-size="10" fill="var(--muted-foreground)" class="mono">복사 {acc:.1f}% · 헤드 {nh}개</text>')
            parts.append(f'<rect x="4" y="{y+17}" width="322" height="14" rx="4" fill="var(--muted)"/>')
            parts.append(f'<rect x="4" y="{y+17}" width="{(acc/45.0)*322:.1f}" height="14" rx="4" fill="{c}"/>')
        parts.append('<text x="4" y="160" font-size="9.5" fill="var(--muted-foreground)">최강 헤드: Medium L7H4 (0.799) · Large L6H9 (0.795)</text>')
        return f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:170px;display:block;">{"".join(parts)}</svg>'

    # Mini SVG 2: RoPE cliff 0..512
    def svg_a2() -> str:
        w, h = 330, 170
        pl, pr, pt, pb = 34, 14, 12, 24
        pw, ph = w - pl - pr, h - pt - pb
        rx = lambda p: pl + (p / 512.0) * pw
        ry = lambda v: pt + (1.0 - (v - 3.5) / (16.5 - 3.5)) * ph
        parts = []
        x256 = rx(256)
        parts.append(f'<rect x="{x256:.1f}" y="{pt}" width="{pl+pw-x256:.1f}" height="{ph}" fill="var(--destructive)" fill-opacity="0.10"/>')
        for yv in [4, 7, 10, 13]:
            y = ry(yv)
            parts.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{pl+pw}" y2="{y:.1f}" stroke="var(--border)"/>')
            parts.append(f'<text x="{pl-5}" y="{y+3.5:.1f}" text-anchor="end" font-size="9.5" fill="var(--muted-foreground)" class="mono">{yv}</text>')
        for xp in [0, 128, 256, 384, 512]:
            parts.append(f'<text x="{rx(xp):.1f}" y="{pt+ph+15}" text-anchor="middle" font-size="9.5" fill="var(--muted-foreground)" class="mono">{xp}</text>')
        parts.append(f'<line x1="{x256:.1f}" y1="{pt}" x2="{x256:.1f}" y2="{pt+ph}" stroke="var(--destructive)" stroke-width="1.4" stroke-dasharray="4,3"/>')
        cc = {"tiny": "var(--chart-3)", "medium": "var(--chart-1)", "large": "var(--chart-2)"}
        for k in ("tiny", "medium", "large"):
            pts = [(rx(b["pos_mid"]), ry(min(15.2, b["ce"]))) for b in a2["models"][k]["pos_512_binned8"]]
            parts.append(f'<path d="{poly_path(pts)}" fill="none" stroke="{cc[k]}" stroke-width="2.1"/>')
        parts.append(f'<text x="{x256+4:.1f}" y="{pt+10}" font-size="9" font-weight="700" fill="var(--destructive)">ctx=256 한계</text>')
        return f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:170px;display:block;">{"".join(parts)}</svg>'

    # Mini SVG 3: Decoding rescue (T=0.3 rep_penalty)
    def svg_a3() -> str:
        w, h = 330, 170
        pl, pr, pt, pb = 36, 28, 12, 24
        pw, ph = w - pl - pr, h - pt - pb
        tx = lambda i: pl + (i / 3.0) * pw
        ty = lambda v: pt + (1.0 - v / 32.0) * ph
        parts = []
        for yv in [0, 10, 20, 30]:
            y = ty(yv)
            parts.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{pl+pw}" y2="{y:.1f}" stroke="var(--border)"/>')
            parts.append(f'<text x="{pl-5}" y="{y+3.5:.1f}" text-anchor="end" font-size="9.5" fill="var(--muted-foreground)" class="mono">{yv}%</text>')
        for i, p in enumerate([1.0, 1.1, 1.2, 1.35]):
            parts.append(f'<text x="{tx(i):.1f}" y="{pt+ph+15}" text-anchor="middle" font-size="9.5" fill="var(--muted-foreground)" class="mono">rep={p:.2f}</text>')
        cc = {"medium": "var(--chart-1)", "large": "var(--chart-2)"}
        for m in ("medium", "large"):
            rows = a3["models"][m]["summary"][:4]
            pts = [(tx(i), ty(r["avg_rep4"] * 100)) for i, r in enumerate(rows)]
            parts.append(f'<path d="{poly_path(pts)}" fill="none" stroke="{cc[m]}" stroke-width="2.2"/>')
            for px, py in pts:
                parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.4" fill="{cc[m]}" stroke="var(--card)" stroke-width="1.3"/>')
        parts.append(f'<text x="{pl+pw}" y="{pt+12}" text-anchor="end" font-size="9" font-weight="700" fill="var(--chart-2)">최적: T=0.7 top_p=0.9 +1.10 (rep4 1.5%)</text>')
        return f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:170px;display:block;">{"".join(parts)}</svg>'

    # Mini SVG 4: Grokking log-step
    def svg_a4() -> str:
        w, h = 330, 170
        pl, pr, pt, pb = 36, 16, 12, 24
        pw, ph = w - pl - pr, h - pt - pb
        r1 = a4["runs"]["wd_1.0"]
        r0 = a4["runs"]["wd_0.0"]
        lx_max = math.log10(r1["max_steps"])
        xs = lambda s: pl + math.log10(max(1, s)) / lx_max * pw
        ay = lambda v: pt + (1.0 - v) * ph
        parts = []
        for yv in [0.0, 0.5, 1.0]:
            y = ay(yv)
            parts.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{pl+pw}" y2="{y:.1f}" stroke="var(--border)"/>')
            parts.append(f'<text x="{pl-5}" y="{y+3.5:.1f}" text-anchor="end" font-size="9.5" fill="var(--muted-foreground)" class="mono">{int(yv*100)}%</text>')
        for p10 in [1, 10, 100, 1000, 10000]:
            parts.append(f'<text x="{xs(p10):.1f}" y="{pt+ph+15}" text-anchor="middle" font-size="9" fill="var(--muted-foreground)" class="mono">{p10}</text>')
        parts.append(f'<path d="{poly_path([(xs(r["step"]), ay(r["val_acc"])) for r in r0["history"]])}" fill="none" stroke="var(--muted-foreground)" stroke-width="1.6" stroke-dasharray="4,3"/>')
        parts.append(f'<path d="{poly_path([(xs(r["step"]), ay(r["train_acc"])) for r in r1["history"]])}" fill="none" stroke="var(--chart-1)" stroke-width="2"/>')
        parts.append(f'<path d="{poly_path([(xs(r["step"]), ay(r["val_acc"])) for r in r1["history"]])}" fill="none" stroke="var(--chart-2)" stroke-width="2.4"/>')
        best1 = max(r1["history"], key=lambda x: x["val_acc"])
        best0 = max(r0["history"], key=lambda x: x["val_acc"])
        parts.append(f'<text x="{pl+4}" y="{pt+12}" text-anchor="start" font-size="9" font-weight="700" fill="var(--chart-2)">wd=1.0 최고 {best1["val_acc"]*100:.1f}% vs wd=0.0 {best0["val_acc"]*100:.1f}%</text>')
        return f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:170px;display:block;">{"".join(parts)}</svg>'

    r1 = a4["runs"]["wd_1.0"]
    best1 = max(r1["history"], key=lambda x: x["val_acc"])
    best0 = max(a4["runs"]["wd_0.0"]["history"], key=lambda x: x["val_acc"])
    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Part 3 Exp 03 Dashboard</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: var(--font-sans, -apple-system, BlinkMacSystemFont, sans-serif); color: var(--foreground); }}
  .leg {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 11.5px; color: var(--muted-foreground); font-weight: 600; margin-bottom: 10px; }}
  .dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 5px; vertical-align: middle; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-bottom: 12px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: var(--radius, 10px); padding: 11px 13px; }}
  .kpi-l {{ font-size: 11px; color: var(--muted-foreground); font-weight: 600; }}
  .kpi-v {{ font-size: 17px; font-weight: 800; margin-top: 3px; font-family: var(--font-mono, ui-monospace, monospace); }}
  .kpi-s {{ font-size: 10.5px; color: var(--muted-foreground); margin-top: 2px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(310px, 1fr)); gap: 12px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: var(--radius, 10px); padding: 13px 15px; }}
  .ch {{ font-size: 13px; font-weight: 700; margin-bottom: 2px; color: var(--foreground); }}
  .cs {{ font-size: 11px; color: var(--muted-foreground); margin-bottom: 6px; }}
  .mono {{ font-family: var(--font-mono, ui-monospace, monospace); }}
</style>
</head>
<body>
  <div class="leg">
    <span><span class="dot" style="background:var(--chart-3)"></span>Tiny 8.95M</span>
    <span><span class="dot" style="background:var(--chart-1)"></span>Medium 33.83M</span>
    <span><span class="dot" style="background:var(--chart-2)"></span>Large 90.38M</span>
    <span>로컬 Apple Silicon MPS · 추가 GPU 비용 ₩0</span>
  </div>
  <div class="kpis">
    <div class="kpi">
      <div class="kpi-l">A1 인덕션 헤드 (Large)</div>
      <div class="kpi-v" style="color:var(--chart-2)">9개 · 0.795</div>
      <div class="kpi-s">복사 23.2% → 34.1% (-7.79 CE)</div>
    </div>
    <div class="kpi">
      <div class="kpi-l">A2 문맥 이득 & RoPE 한계</div>
      <div class="kpi-v" style="color:var(--chart-1)">-1.27 CE</div>
      <div class="kpi-s">pos 0→255 개선 · >256 급붕괴</div>
    </div>
    <div class="kpi">
      <div class="kpi-l">A3 저온 반복 구제</div>
      <div class="kpi-v" style="color:var(--chart-2)">21.5% → 1.5%</div>
      <div class="kpi-s">T=0.7 top_p=0.9 + rep 1.1 ★</div>
    </div>
    <div class="kpi">
      <div class="kpi-l">A4 그로킹 (mod 31)</div>
      <div class="kpi-v" style="color:var(--chart-2)">최고 {best1['val_acc']*100:.1f}%</div>
      <div class="kpi-s">wd=1.0 @5400 vs wd=0.0 {best0['val_acc']*100:.1f}%</div>
    </div>
  </div>
  <div class="grid">
    <div class="card">
      <div class="ch">A1. 인덕션 헤드 & 무작위 토큰 복사</div>
      <div class="cs">모델이 커질수록 인덕션 헤드 수(2→5→9)와 복사 정확도 동반 상승</div>
      {svg_a1()}
    </div>
    <div class="card">
      <div class="ch">A2. RoPE 외삽 절벽 (pos 0 → 511)</div>
      <div class="cs">Tiny는 256 직후 즉시 폭발(13.3), Large는 ~300까지 버틴 뒤 붕괴</div>
      {svg_a2()}
    </div>
    <div class="card">
      <div class="ch">A3. T=0.3 반복 붕괴 구제 (rep_penalty)</div>
      <div class="cs">rep_penalty 1.0→1.35로 저온 반복 붕괴 소멸 (1.35는 단답화 주의)</div>
      {svg_a3()}
    </div>
    <div class="card">
      <div class="ch">A4. 그로킹 상전이 ((a+b) mod 31, 로그 스텝)</div>
      <div class="cs">암기 100%(@{r1['milestones']['train_acc_99_step']}) 후 긴 정체를 거쳐 Val 급상승</div>
      {svg_a4()}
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
    a1 = json.loads((REP_DIR / "exp03_induction_head.json").read_text(encoding="utf-8"))
    a2 = json.loads((REP_DIR / "exp03_context_rope.json").read_text(encoding="utf-8"))
    a3 = json.loads((REP_DIR / "exp03_decoding_rescue.json").read_text(encoding="utf-8"))
    a4 = json.loads((REP_DIR / "exp03_grokking.json").read_text(encoding="utf-8"))

    charts = [
        ("01_induction_heads_and_icl", build_chart1_induction(a1)),
        ("02_context_position_and_rope_cliff", build_chart2_context_rope(a2)),
        ("03_decoding_rescue_rep_penalty", build_chart3_decoding(a3)),
        ("04_grokking_phase_transition", build_chart4_grokking(a4)),
    ]
    for stem, (html_str, w, h) in charts:
        hp = OUT_DIR / f"{stem}.html"
        pp = OUT_DIR / f"{stem}.png"
        hp.write_text(html_str, encoding="utf-8")
        render_png(hp, pp, w, h)
        hp.unlink()
        print(f"[EXPORT] {pp} ({w*2}x{h*2}px @2x)")

    DASHBOARD_HTML.write_text(build_dashboard_html(a1, a2, a3, a4), encoding="utf-8")
    print(f"[EXPORT] {DASHBOARD_HTML}")


if __name__ == "__main__":
    main()
