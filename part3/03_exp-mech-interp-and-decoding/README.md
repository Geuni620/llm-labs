# Part 3 Exp 03 — 메커니즘 해석 · 문맥/RoPE · 디코딩 구제 · 그로킹 (₩0 로컬 실험)

이미 학습된 Part 3 체크포인트(`Tiny 8.95M`, `Medium 33.83M`, `Large 90.38M`)와 로컬 Apple Silicon(MPS)만을 사용해 추가 GPU 비용 없이(`₩0`) 다음 4가지 핵심 현상을 실측 검증합니다.

1. **인덕션 헤드 & 인컨텍스트 러닝 (`src/exp_induction_head.py`)**
   - 무작위 토큰열 2회 반복 복사 과제(Olsson et al., 2022) + 한국어 반사실적(Counterfactual) ICL 프롬프트
   - 전 레이어·헤드의 Induction Score / Prev-Token Score 산출 및 실제 어텐션 히트맵 추출
2. **문맥 위치별 Loss (`pos 0→255`) & RoPE 길이 외삽 (`ctx 256→512`) (`src/exp_context_and_rope.py`)**
   - 단일 연속 문단(`val.bin`) 기준 위치별 손실 하락 곡선 및 학습 길이(`256`) 초과 시 RoPE 붕괴 실측
3. **저온 반복 붕괴 구제 (`src/exp_decoding_rescue.py`)**
   - `T=0.3` 반복 붕괴 구간에 `repetition_penalty (1.10/1.20/1.35)` 및 `top_p=0.90` 적용 대조
4. **그로킹(Grokking) 직접 재현 (`src/exp_grokking.py`)**
   - `(a + b) mod 31` (`961`쌍 중 `384`쌍 학습, `577`쌍 검증)에서 `weight_decay=1.0` vs `0.0` 상전이 비교
