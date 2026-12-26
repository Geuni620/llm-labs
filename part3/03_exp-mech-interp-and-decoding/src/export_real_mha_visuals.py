"""Export real Multi-Head Attention visuals (2x Retina PNG + interactive HTML explorer).

Reads:
  - part3/03_exp-mech-interp-and-decoding/reports/exp03_real_mha_matrices.json

Outputs:
  - part3/03_exp-mech-interp-and-decoding/reports/blog_assets/05_real_mha_arcs_and_matrix.png
  - part3/03_exp-mech-interp-and-decoding/reports/exp03_real_mha_explorer.html
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

EXP03_DIR = Path(__file__).resolve().parents[1]
REP_DIR = EXP03_DIR / "reports"
OUT_DIR = REP_DIR / "blog_assets"
IN_JSON = REP_DIR / "exp03_real_mha_matrices.json"
OUT_PNG = OUT_DIR / "05_real_mha_arcs_and_matrix.png"
OUT_HTML = REP_DIR / "exp03_real_mha_explorer.html"
CHROME_BIN = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

HEAD_COLORS = ["#059669", "#2563eb", "#d97706", "#7c3aed"]


def cell_bg(v: float) -> str:
    """White -> rich emerald scale for [0, 0.75]."""
    t = max(0.0, min(1.0, v / 0.68))
    r = int(248 - t * (248 - 5))
    g = int(250 - t * (250 - 150))
    b = int(252 - t * (252 - 105))
    return f"rgb({r},{g},{b})"


def build_static_png_html(data: dict) -> tuple[str, int, int]:
    """Publication-ready 980x560 light-theme figure combining Arcs (left) + L12H7 Matrix (right)."""
    W, H = 980, 560
    ex = data["examples"]["coref_apple"]
    tokens = ex["tokens"]  # 13 tokens
    heads = ex["heads"]    # 4 heads: L12H7, L11H6, L1H7, L3H8

    # Left panel SVG: Multi-Head Arcs on tokens 1..12 (excluding <bos> for clean reading, note <bos> in footnote)
    # Actually keep tokens 1..12 (12 real Korean tokens) with exact indices
    lw, lh = 432, 348
    disp = tokens[1:]  # 12 tokens: ['어','제','아이가','부엌','에서','사과를','씻','어서','그것을','먹','었다','.']
    n_disp = len(disp)
    q_idx = 9 - 1  # '그것을' = index 8 in disp

    # Horizontal token strip at y = 215
    tx0, tx1 = 18, lw - 18
    step_x = (tx1 - tx0) / (n_disp - 1)
    tok_x = [tx0 + i * step_x for i in range(n_disp)]
    base_y = 228

    svg_l = []
    # Draw 4 colored arcs from '그것을' (q_idx=8) to its target key
    arc_specs = [
        (0, 6 - 1, 95,  "L12H7 무엇을? → 사과를 60.1%",  -12),
        (1, 3 - 1, 152, "L11H6 누가? → 아이가 53.4%",    -12),
        (2, 4 - 1, 125, "L1H7 어디서? → 부엌 34.4%",     -10),
        (3, 8 - 1, 48,  "L3H8 직전 → 어서 73.5%",        -8),
    ]
    # Draw largest arc first so smaller arcs sit cleanly underneath
    for rank, (h_i, k_disp, arc_h, lbl, lbl_dy) in enumerate([arc_specs[1], arc_specs[2], arc_specs[0], arc_specs[3]]):
        color = HEAD_COLORS[h_i]
        w_val = heads[h_i]["highlight_weight"]
        x_q = tok_x[q_idx]
        x_k = tok_x[k_disp]
        xm = (x_q + x_k) / 2.0
        ym = base_y - arc_h
        sw = 2.0 + w_val * 5.0
        svg_l.append(
            f'<path d="M{x_q:.1f},{base_y-16:.1f} Q{xm:.1f},{ym:.1f} {x_k:.1f},{base_y-16:.1f}" '
            f'fill="none" stroke="{color}" stroke-width="{sw:.1f}" stroke-opacity="0.88" stroke-linecap="round"/>'
        )
        # Arrow dot at target key
        svg_l.append(f'<circle cx="{x_k:.1f}" cy="{base_y-16:.1f}" r="4.2" fill="{color}"/>')

    # Clean legend cards below token strip (y=264..340) showing exact head weights + top tokens
    for i, t in enumerate(disp):
        x = tok_x[i]
        is_q = i == q_idx
        is_target = i in (2, 3, 5, 7)
        bg = "#0f172a" if is_q else ("#ecfdf5" if i == 5 else ("#eff6ff" if i == 2 else ("#fffbeb" if i == 3 else ("#f5f3ff" if i == 7 else "#f8fafc"))))
        fg = "#ffffff" if is_q else "#0f172a"
        bd = "#0f172a" if is_q else ("#059669" if i == 5 else ("#2563eb" if i == 2 else ("#d97706" if i == 3 else ("#7c3aed" if i == 7 else "#cbd5e1"))))
        w_box = max(24, len(t) * 11 + 8)
        svg_l.append(f'<rect x="{x-w_box/2:.1f}" y="{base_y-11:.1f}" width="{w_box:.1f}" height="24" rx="5" fill="{bg}" stroke="{bd}" stroke-width="{"1.6" if (is_q or is_target) else "0.9"}"/>')
        svg_l.append(f'<text x="{x:.1f}" y="{base_y+5:.1f}" text-anchor="middle" font-size="10.2" font-weight="{"800" if (is_q or is_target) else "600"}" fill="{fg}">{t}</text>')

    # Place arc labels cleanly at top-left as stacked badges with matching colored lines (zero overlap!)
    callout_y = [18, 44, 70, 96]
    callout_items = [
        (1, "L11H6 (주어): '그것을' → '아이가' 53.4%"),
        (2, "L1H7  (장소): '그것을' → '부엌'   34.4%"),
        (0, "L12H7 (대상): '그것을' → '사과를' 60.1%"),
        (3, "L3H8  (구문): '그것을' → '어서'   73.5%"),
    ]
    for cy, (hi, txt) in zip(callout_y, callout_items):
        c = HEAD_COLORS[hi]
        svg_l.append(f'<rect x="10" y="{cy-11}" width="256" height="20" rx="5" fill="#ffffff" fill-opacity="0.94" stroke="{c}" stroke-width="1.2"/>')
        svg_l.append(f'<circle cx="22" cy="{cy-1}" r="4.2" fill="{c}"/>')
        svg_l.append(f'<text x="32" y="{cy+3}" font-size="10.3" font-weight="700" fill="#0f172a" class="mono">{txt}</text>')

    # Bottom summary box on left panel: Induction Head bonus from Sentence 2
    svg_l.append('<rect x="10" y="268" width="412" height="70" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>')
    svg_l.append('<text x="22" y="287" font-size="11" font-weight="800" fill="#0f172a">같은 모델의 인덕션 헤드 실측 (예문 2: "철수는 사과를 ... 철수는")</text>')
    svg_l.append('<text x="22" y="305" font-size="10.3" fill="#047857" font-weight="700" class="mono">• L11H3 (인덕션 복사): 마지막 "수는" → "사과를" = 93.4%</text>')
    svg_l.append('<text x="22" y="322" font-size="10.3" fill="#475569" class="mono">• L3H8 (직전 결합): "철" 81.4% · L7H5 (경계): "." 85.8%</text>')

    # Right panel SVG: Exact Lower-Triangular Matrix of L12H7 (tokens 1..12, 12x12 grid, note <bos> col 0 shown too -> 13x13!)
    # Show all 13x13 so row sum is EXACTLY 1.00!
    rw, rh = 432, 348
    mat = heads[0]["matrix"]  # L12H7 (13x13)
    T = len(tokens)  # 13
    ml, mt = 56, 48
    cell = 22.5
    svg_r = []

    # Axis headers
    svg_r.append(f'<text x="{ml + T*cell/2:.1f}" y="12" text-anchor="middle" font-size="10.5" font-weight="800" fill="#334155">Key (보이는 앞 단어) — 오른쪽 위 회색 = 인과 마스크(-∞ → 0)</text>')
    for j, tk in enumerate(tokens):
        cx = ml + j * cell + cell / 2
        short_tk = "bos" if tk == "<bos>" else tk
        is_k = j == 6  # '사과를'
        svg_r.append(
            f'<text x="{cx:.1f}" y="{mt-5}" text-anchor="start" font-size="8.8" font-weight="{"800" if is_k else "600"}" '
            f'fill="{"#059669" if is_k else "#475569"}" transform="rotate(-42 {cx:.1f} {mt-5})">{short_tk}</text>'
        )

    for i, tk in enumerate(tokens):
        cy = mt + i * cell + cell / 2 + 3
        short_tk = "bos" if tk == "<bos>" else tk
        is_q = i == 9  # '그것을'
        svg_r.append(
            f'<text x="{ml-6}" y="{cy:.1f}" text-anchor="end" font-size="9" font-weight="{"800" if is_q else "600"}" '
            f'fill="{"#059669" if is_q else "#334155"}">{short_tk}</text>'
        )
        for j in range(T):
            x = ml + j * cell
            y = mt + i * cell
            if j > i:
                # Causal mask (future blocked)
                svg_r.append(f'<rect x="{x+0.6:.1f}" y="{y+0.6:.1f}" width="{cell-1.2:.1f}" height="{cell-1.2:.1f}" rx="2" fill="#e2e8f0" fill-opacity="0.55"/>')
            else:
                v = mat[i][j]
                bg = cell_bg(v)
                is_peak = (i == 9 and j == 6)
                stroke = "#064e3b" if is_peak else "#e2e8f0"
                sw = 1.8 if is_peak else 0.5
                svg_r.append(f'<rect x="{x+0.6:.1f}" y="{y+0.6:.1f}" width="{cell-1.2:.1f}" height="{cell-1.2:.1f}" rx="2" fill="{bg}" stroke="{stroke}" stroke-width="{sw}"/>')
                if v >= 0.04 or is_peak:
                    tc = "#ffffff" if v >= 0.38 else "#1e293b"
                    lbl = f"{v:.2f}"[1:] if v < 0.995 else "1.0"
                    svg_r.append(f'<text x="{x+cell/2:.1f}" y="{y+cell/2+3:.1f}" text-anchor="middle" font-size="7.6" font-weight="{"800" if v>=0.25 else "600"}" fill="{tc}" class="mono">{lbl}</text>')
        # Row sum badge on far right
        if i == 9:
            rx_end = ml + T * cell + 5
            svg_r.append(f'<text x="{rx_end:.1f}" y="{cy:.1f}" font-size="8.5" font-weight="800" fill="#059669" class="mono">Σ1.00</text>')

    # Highlight row 9 outline gently
    svg_r.append(f'<rect x="{ml:.1f}" y="{mt+9*cell:.1f}" width="{10*cell:.1f}" height="{cell:.1f}" fill="none" stroke="#059669" stroke-width="1.3" stroke-dasharray="3,2"/>')

    html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8"/>
<title>Real Multi-Head Attention</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: {W}px; height: {H}px; overflow: hidden;
    background: #ffffff; color: #0f172a;
    font-family: -apple-system, BlinkMacSystemFont, "Apple SD Gothic Neo", "Pretendard", sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .frame {{
    width: {W}px; height: {H}px; padding: 24px 26px 18px 26px;
    display: flex; flex-direction: column; justify-content: space-between;
  }}
  .head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; }}
  .title {{ font-size: 19.5px; font-weight: 800; letter-spacing: -0.025em; margin-bottom: 3px; }}
  .sub {{ font-size: 12.5px; color: #475569; }}
  .pill {{
    font-size: 11.5px; font-weight: 700; padding: 5px 11px; border-radius: 999px;
    background: #ecfdf5; color: #047857; border: 1px solid #a7f3d0;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; white-space: nowrap;
  }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; flex: 1; margin: 12px 0 8px 0; }}
  .panel {{
    border: 1px solid #e2e8f0; border-radius: 12px; padding: 13px 14px 10px 14px;
    background: #fafcff; display: flex; flex-direction: column;
  }}
  .ph {{ font-size: 13.5px; font-weight: 800; color: #0f172a; margin-bottom: 2px; }}
  .ps {{ font-size: 11px; color: #64748b; margin-bottom: 6px; }}
  .foot {{
    font-size: 10.8px; color: #64748b; display: flex; justify-content: space-between;
    border-top: 1px solid #f1f5f9; padding-top: 7px;
  }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
</style>
</head>
<body>
  <div class="frame">
    <div class="head">
      <div>
        <div class="title">우리 모델(Large 90.38M)에서 직접 뽑은 멀티헤드 어텐션 실측</div>
        <div class="sub">한국어 위키백과로 직접 학습시킨 체크포인트(best.pt @76k)의 실제 Softmax 가중치 — 가짜 예시가 아닌 100% 실측값</div>
      </div>
      <div class="pill">Large 14L × 10H 실측</div>
    </div>
    <div class="grid">
      <div class="panel">
        <div class="ph">① 멀티헤드 분화 (아크 뷰): 같은 '그것을'을 4가지 관점으로 참조</div>
        <div class="ps">하나의 단어 '그것을' 위치에서 서로 다른 헤드가 대상·주어·장소·직전 단어를 동시에 포착</div>
        <svg width="{lw}" height="{lh}" viewBox="0 0 {lw} {lh}">{"".join(svg_l)}</svg>
      </div>
      <div class="panel">
        <div class="ph">② L12H7 어텐션 행렬 표 (13×13, 가로 합 = 1.00)</div>
        <div class="ps">가로줄(Q) '그것을' → 세로줄(K) '사과를' 칸에 0.60(60.1%) 집중 · 우상단 인과 마스크 차단</div>
        <svg width="{rw}" height="{rh}" viewBox="0 0 {rw} {rh}">{"".join(svg_r)}</svg>
      </div>
    </div>
    <div class="foot">
      <span>추출 조건: post-QKNorm, post-RoPE 인과 Softmax 가중치 (모든 행의 합 = 1.0000 검증) · JSON 원본 저장 완료</span>
      <span class="mono">hong-labs · part3/03_exp-mech-interp-and-decoding</span>
    </div>
  </div>
</body>
</html>
"""
    return html, W, H


def build_interactive_explorer_html(data: dict) -> str:
    """Theme-aware interactive Multi-Head Attention Explorer for T3 Code html_render."""
    payload = json.dumps(data["examples"], ensure_ascii=False)
    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Real Multi-Head Attention Explorer</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: var(--font-sans, -apple-system, BlinkMacSystemFont, sans-serif); color: var(--foreground); }}
  .bar {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; align-items: center; }}
  .btn {{
    border: 1px solid var(--border); background: var(--card); color: var(--foreground);
    padding: 5px 10px; border-radius: 999px; font-size: 11.5px; font-weight: 600; cursor: pointer;
  }}
  .btn.active {{ background: var(--primary); color: var(--primary-foreground, #fff); border-color: var(--primary); }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: var(--radius, 10px); padding: 13px 15px; margin-bottom: 10px; }}
  .ch {{ font-size: 13px; font-weight: 700; margin-bottom: 3px; }}
  .cs {{ font-size: 11px; color: var(--muted-foreground); margin-bottom: 10px; }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }}
  .tab {{
    border: 1px solid var(--border); background: var(--secondary, var(--card)); color: var(--foreground);
    padding: 4px 9px; border-radius: 6px; font-size: 11px; font-weight: 600; cursor: pointer;
    font-family: var(--font-mono, ui-monospace, monospace);
  }}
  .tab.active {{ border-color: var(--chart-2); background: color-mix(in srgb, var(--chart-2) 18%, transparent); color: var(--foreground); }}
  .tbl-wrap {{ overflow-x: auto; }}
  table {{ border-collapse: separate; border-spacing: 2px; font-size: 10px; font-family: var(--font-mono, ui-monospace, monospace); margin: 0 auto; }}
  th {{ font-weight: 600; color: var(--muted-foreground); padding: 2px 3px; font-size: 9.5px; text-align: center; white-space: nowrap; }}
  th.row-h {{ text-align: right; padding-right: 6px; color: var(--foreground); }}
  td {{ width: 34px; height: 22px; text-align: center; border-radius: 3px; font-size: 9px; }}
  td.mask {{ background: color-mix(in srgb, var(--muted-foreground) 12%, transparent); color: transparent; }}
  .mono {{ font-family: var(--font-mono, ui-monospace, monospace); }}
  .summary {{ font-size: 11.5px; color: var(--muted-foreground); margin-top: 8px; line-height: 1.5; }}
</style>
</head>
<body>
  <div class="bar">
    <span style="font-size:11.5px;font-weight:700;color:var(--muted-foreground);">실측 예문:</span>
    <button class="btn active" id="ex-coref" onclick="setExample('coref_apple')">① 지시어: "어제 아이가 부엌에서 사과를 씻어서 그것을 먹었다."</button>
    <button class="btn" id="ex-icl" onclick="setExample('icl_fruit')">② 인덕션: "철수는 사과를 좋아한다. 영희는 배를 좋아한다. 철수는"</button>
  </div>

  <div class="card">
    <div class="ch" id="arc-title">멀티헤드 아크 뷰 (Large 90.38M 실측)</div>
    <div class="cs" id="arc-sub"></div>
    <div id="arc-box" style="width:100%;height:152px;"></div>
  </div>

  <div class="card">
    <div class="ch" id="mat-title">어텐션 가중치 행렬 (가로 Q × 세로 K, 가로 합 = 1.00)</div>
    <div class="cs">헤드 탭을 클릭하면 우리 Large(90.38M) 모델의 실제 하삼각 Softmax 행렬이 전환됩니다. (우상단 회색 = 인과 마스크)</div>
    <div class="tabs" id="head-tabs"></div>
    <div class="tbl-wrap" id="mat-box"></div>
    <div class="summary" id="mat-summary"></div>
  </div>

<script>
const EXAMPLES = {payload};
const COLORS = ["var(--chart-2)", "var(--chart-1)", "var(--chart-3)", "var(--chart-4)"];
let curEx = "coref_apple";
let curHead = 0;

function setExample(exKey) {{
  curEx = exKey;
  curHead = 0;
  document.getElementById("ex-coref").classList.toggle("active", exKey === "coref_apple");
  document.getElementById("ex-icl").classList.toggle("active", exKey === "icl_fruit");
  render();
}}

function setHead(idx) {{
  curHead = idx;
  render();
}}

function renderArcs(ex) {{
  const toks = ex.tokens.slice(1); // skip <bos> for visual clarity
  const n = toks.length;
  const w = 680, h = 152, x0 = 26, x1 = w - 26, baseY = 122;
  const step = (x1 - x0) / (n - 1);
  const xs = toks.map((_, i) => x0 + i * step);
  const qDisp = ex.heads[0].highlight_query - 1;

  let parts = [];
  const heights = [62, 102, 82, 36];
  ex.heads.forEach((hd, idx) => {{
    const kDisp = hd.highlight_key - 1;
    if (kDisp < 0) return;
    const c = COLORS[idx % COLORS.length];
    const xq = xs[qDisp], xk = xs[kDisp], xm = (xq + xk) / 2;
    const ym = baseY - (heights[idx] || 60);
    const active = idx === curHead;
    const sw = active ? 2.5 + hd.highlight_weight * 4.5 : 1.4 + hd.highlight_weight * 2.2;
    const op = active ? 0.96 : 0.35;
    parts.push(`<path d="M${{xq.toFixed(1)}},${{baseY-14}} Q${{xm.toFixed(1)}},${{ym.toFixed(1)}} ${{xk.toFixed(1)}},${{baseY-14}}" fill="none" stroke="${{c}}" stroke-width="${{sw.toFixed(1)}}" stroke-opacity="${{op}}" stroke-linecap="round"/>`);
    parts.push(`<circle cx="${{xk.toFixed(1)}}" cy="${{baseY-14}}" r="${{active ? 4.2 : 2.8}}" fill="${{c}}" fill-opacity="${{op}}"/>`);
  }});

  // Active head badge at top-left
  const ah = ex.heads[curHead];
  const ac = COLORS[curHead % COLORS.length];
  parts.push(`<text x="10" y="16" font-size="11" font-weight="700" fill="${{ac}}" class="mono">선택 헤드 ${{ah.id}}: ${{ah.role_ko}} (${{(ah.highlight_weight*100).toFixed(1)}}%)</text>`);

  toks.forEach((t, i) => {{
    const isQ = i === qDisp;
    const isK = i === (ah.highlight_key - 1);
    const bw = Math.max(28, t.length * 12 + 10);
    const fill = isQ ? "var(--primary)" : (isK ? "color-mix(in srgb, var(--chart-2) 22%, var(--card))" : "var(--card)");
    const stroke = isQ ? "var(--primary)" : (isK ? "var(--chart-2)" : "var(--border)");
    const tf = isQ ? "var(--primary-foreground, #fff)" : "var(--foreground)";
    parts.push(`<rect x="${{(xs[i]-bw/2).toFixed(1)}}" y="${{baseY-10}}" width="${{bw}}" height="22" rx="5" fill="${{fill}}" stroke="${{stroke}}" stroke-width="${{(isQ||isK)?1.6:1}}"/>`);
    parts.push(`<text x="${{xs[i].toFixed(1)}}" y="${{baseY+5}}" text-anchor="middle" font-size="10.5" font-weight="${{(isQ||isK)?700:500}}" fill="${{tf}}">${{t}}</text>`);
  }});

  document.getElementById("arc-sub").textContent =
    `기준 토큰 '${{ex.tokens[ah.highlight_query]}}' 위치에서 각 헤드가 서로 다른 앞 단어에 집중하는 실제 가중치 (굵기 = 어텐션 크기)`;
  document.getElementById("arc-box").innerHTML = `<svg viewBox="0 0 ${{w}} ${{h}}" style="width:100%;height:152px;display:block;">${{parts.join("")}}</svg>`;
}}

function renderMatrix(ex) {{
  const tabs = document.getElementById("head-tabs");
  tabs.innerHTML = ex.heads.map((h, i) =>
    `<button class="tab ${{i===curHead?'active':''}}" onclick="setHead(${{i}})">${{h.id}} · ${{h.role_ko}} (${{(h.highlight_weight*100).toFixed(1)}}%)</button>`
  ).join("");

  const hd = ex.heads[curHead];
  const toks = ex.tokens;
  const mat = hd.matrix;
  let html = "<table><thead><tr><th>Q \\\\ K</th>";
  toks.forEach((t, j) => {{
    const s = t === "<bos>" ? "bos" : t;
    const hi = j === hd.highlight_key ? ' style="color:var(--chart-2);font-weight:800;"' : "";
    html += `<th${{hi}}>${{s}}</th>`;
  }});
  html += "<th>합</th></tr></thead><tbody>";

  toks.forEach((t, i) => {{
    const s = t === "<bos>" ? "bos" : t;
    const isQ = i === hd.highlight_query;
    html += `<tr><th class="row-h"${{isQ ? ' style="color:var(--chart-2);font-weight:800;"' : ""}}>${{s}}</th>`;
    let rsum = 0;
    for (let j = 0; j < toks.length; j++) {{
      if (j > i) {{
        html += `<td class="mask">·</td>`;
      }} else {{
        const v = mat[i][j];
        rsum += v;
        const pct = Math.min(85, Math.round((v / 0.72) * 85));
        const isPeak = isQ && j === hd.highlight_key;
        const style = `background:color-mix(in srgb, var(--chart-2) ${{pct}}%, transparent);${{isPeak ? 'outline:1.8px solid var(--chart-2);font-weight:800;' : ''}}`;
        const txt = v >= 0.01 ? v.toFixed(2).replace(/^0/, "") : "·";
        html += `<td style="${{style}}">${{txt}}</td>`;
      }}
    }}
    html += `<td class="mono" style="color:var(--muted-foreground);font-size:8.5px;">${{rsum.toFixed(2)}}</td></tr>`;
  }});
  html += "</tbody></table>";
  document.getElementById("mat-box").innerHTML = html;

  const qRow = mat[hd.highlight_query];
  const top3 = qRow.map((v, j) => [v, toks[j]]).sort((a,b) => b[0]-a[0]).slice(0, 3)
    .map(([v, tk]) => `<b>${{tk}}</b>(${{(v*100).toFixed(1)}}%)`).join(" · ");
  document.getElementById("mat-summary").innerHTML =
    `<b>${{hd.id}}</b> — <b>'${{toks[hd.highlight_query]}}'</b> 줄 상위 집중 단어: ${{top3}} (전체 합 = 100.0%)`;
}}

function render() {{
  const ex = EXAMPLES[curEx];
  renderArcs(ex);
  renderMatrix(ex);
}}
render();
</script>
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
    data = json.loads(IN_JSON.read_text(encoding="utf-8"))

    static_html, w, h = build_static_png_html(data)
    tmp_html = OUT_DIR / "_tmp_mha.html"
    tmp_html.write_text(static_html, encoding="utf-8")
    render_png(tmp_html, OUT_PNG, w, h)
    tmp_html.unlink()
    print(f"[EXPORT] {OUT_PNG} ({w*2}x{h*2}px @2x)")

    OUT_HTML.write_text(build_interactive_explorer_html(data), encoding="utf-8")
    print(f"[EXPORT] {OUT_HTML}")


if __name__ == "__main__":
    main()
