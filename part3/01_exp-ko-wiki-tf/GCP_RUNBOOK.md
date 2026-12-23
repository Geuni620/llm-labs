# GCP 서울 L4 GPU 학습 실행 런북 (`part3/01_exp-ko-wiki-tf`)

GPU를 직접 켜고, 중간 스냅샷으로 안전하게 학습한 뒤, 끝나면 VM과 디스크까지 완전히 삭제하기 위한 단계별 가이드입니다.

---

## 0. 로컬 사전 점검 (이미 완료, 비용 $0)

* `reports/dataset_verification.json`: 8/8 데이터 무결성 통과 (`train` 818,548블록, `val` 51,501블록, `<unk>=0`)
* `reports/part2_baseline.json`: Part 2 Kiwi NPLM 기준선 (`full_val_loss=2.8012`, `full_val_ppl=16.46`, **`full_val_bpb=1.3417`**)
* `pytest`: 전체 회귀 테스트 통과
* **체크포인트 보호 장치 (`src/train.py`):**
  * `best.pt`: `val_ce` 신기록 갱신 시 원자적 저장
  * `last.pt` + `last.previous.pt`: 직전 상태 백업 유지
  * `epoch_1.pt` ~ `epoch_4.pt`: 매 에폭 경계 불변 스냅샷 저장
  * `step_010000.pt`, `step_020000.pt`, ...: `--snapshot-interval 10000`마다 불변 스냅샷 저장
  * NaN/Inf 감지 시 기존 체크포인트를 덮어쓰지 않고 즉시 중단

---

## 1. 로컬에서 업로드용 묶음 생성 (~365 MB)

```bash
cd /Users/geuni/Desktop/hong-labs/part3/01_exp-ko-wiki-tf
tar -czf /tmp/part3_exp01_bundle.tar.gz \
  requirements.txt src tokenizer dataset reports/part2_baseline.json
ls -lh /tmp/part3_exp01_bundle.tar.gz
```

---

## 2. GCP 서울 L4 VM 생성 (직접 실행)

* 프로젝트: `nplm-gpu-20261212` / 리전·존: `asia-northeast3-a` (재고 없으면 `-b` 또는 `asia-northeast1-a`)
* 머신: `g2-standard-4` (NVIDIA L4 24GB, 일반 요금 — 크레딧 적용 대상)

```bash
PROJECT_ID=nplm-gpu-20261212
ZONE=asia-northeast3-a
VM_NAME=tf-exp01-l4

gcloud compute instances create "$VM_NAME" \
  --project="$PROJECT_ID" \
  --zone="$ZONE" \
  --machine-type=g2-standard-4 \
  --accelerator=type=nvidia-l4,count=1 \
  --maintenance-policy=TERMINATE \
  --image-family=pytorch-2-9-cu129-ubuntu-2404-nvidia-580 \
  --image-project=deeplearning-platform-release \
  --boot-disk-size=100GB \
  --boot-disk-type=pd-balanced \
  --metadata=install-nvidia-driver=True
```
*(이미지 이름이 시점에 따라 다르면 `gcloud compute images list --project=deeplearning-platform-release --filter="family~pytorch"`로 최신 PyTorch CUDA 이미지 패밀리를 확인하세요.)*

---

## 3. 묶음 전송 & VM 환경 점검

```bash
# 로컬 → VM 전송
gcloud compute scp /tmp/part3_exp01_bundle.tar.gz "$VM_NAME":~/ --project="$PROJECT_ID" --zone="$ZONE"

# SSH 접속
gcloud compute ssh "$VM_NAME" --project="$PROJECT_ID" --zone="$ZONE"
```

VM 안에서 실행:
```bash
mkdir -p ~/exp01 && tar -xzf ~/part3_exp01_bundle.tar.gz -C ~/exp01
cd ~/exp01

nvidia-smi
pip install "tokenizers>=0.20,<1.0" pytest
python -c "import torch; print(torch.__version__, 'cuda:', torch.cuda.is_available(), 'bf16:', torch.cuda.is_bf16_supported())"

# GPU 머신에서도 데이터 무결성 10초 재확인
python src/verify_dataset.py
```

---

## 4. 500스텝 속도·VRAM 시험 주행 (약 1~2분)

```bash
python src/train.py \
  --run-name tf_exp01_pilot \
  --batch-size 32 \
  --max-steps 500 \
  --log-interval 50 \
  --eval-interval 250 \
  --eval-blocks 500 \
  --snapshot-interval 0
```
* 출력되는 `tok/s`, `ce` 하락, `nvidia-smi` VRAM(약 10GB 예상)을 보고 4에폭(`102,318`스텝) 예상 소요 시간을 확인합니다.
* 확인이 끝나면 임시 파일 정리: `rm -rf checkpoints/tf_exp01_pilot logs/tf_exp01_pilot`

---

## 5. `tmux` 안에서 본 학습 실행 (SSH 끊겨도 안전)

```bash
tmux new -s train
cd ~/exp01

python src/train.py \
  --run-name tf_exp01 \
  --batch-size 32 \
  --epochs 4 \
  --lr 1e-3 \
  --min-lr 1e-4 \
  --warmup-steps 1000 \
  --z-loss-coef 1e-4 \
  --log-interval 100 \
  --eval-interval 2000 \
  --eval-blocks 500 \
  --snapshot-interval 10000 \
  --compile
```
* `tmux` 분리(백그라운드 유지): `Ctrl + b` 누른 뒤 `d`
* 다시 붙기: `tmux attach -t train`
* 다른 터미널에서 실시간 진행 확인: `tail -f ~/exp01/logs/tf_exp01/metrics.jsonl`

### 중간 이상 발견 시 롤백 / 점검 방법
```bash
# 특정 중간 스냅샷으로 생성 문장 즉시 점검 (학습에 영향 없음)
python src/generate.py checkpoints/tf_exp01/step_020000.pt --prompt "조선 시대에는" --max-new-tokens 128 --seed 0

# 이상이 생긴 지점 이전의 건강한 스냅샷으로 롤백해 새 run 이름으로 분기 재개
python src/train.py \
  --run-name tf_exp01_rollback \
  --resume checkpoints/tf_exp01/step_020000.pt \
  --epochs 4 --lr 5e-4 --min-lr 5e-5
```

---

## 6. 학습 완료 후 최종 전체 평가 & Part 2 동일 20프롬프트 생성

```bash
# 전체 val 51,501블록 (10,564,007 타깃) 순수 CE PPL & BPB 측정
python src/eval.py checkpoints/tf_exp01/best.pt \
  --max-blocks 0 \
  --out-json logs/tf_exp01/eval_full_val.json

# Part 2와 동일한 20개 시작 문구 × 5시드(총 100개) 생성 + 4-gram 반복률 측정
python src/eval_prompts.py checkpoints/tf_exp01/best.pt \
  --samples-per-prompt 5 \
  --max-new-tokens 200 \
  --out-dir logs/tf_exp01 \
  --prefix prompt_suite_best
```
*(원하면 `epoch_1.pt`, `epoch_2.pt`에도 `eval_prompts.py`를 돌려 블로그용 성장 비교를 뽑을 수 있습니다.)*

---

## 7. 결과 로컬 회수 & VM·디스크 완전 삭제 (필수!)

로컬 맥 터미널에서 실행:
```bash
PROJECT_ID=nplm-gpu-20261212
ZONE=asia-northeast3-a
VM_NAME=tf-exp01-l4
LOCAL_OUT=/Users/geuni/Desktop/hong-labs/part3/01_exp-ko-wiki-tf

mkdir -p "$LOCAL_OUT/checkpoints/tf_exp01" "$LOCAL_OUT/logs/tf_exp01"

# 핵심 결과물 회수 (best.pt, 에폭 스냅샷, 전체 로그·평가·생성 결과)
gcloud compute scp --recurse \
  "$VM_NAME":~/exp01/logs/tf_exp01 \
  "$LOCAL_OUT/logs/" \
  --project="$PROJECT_ID" --zone="$ZONE"

gcloud compute scp \
  "$VM_NAME":~/exp01/checkpoints/tf_exp01/best.pt \
  "$VM_NAME":~/exp01/checkpoints/tf_exp01/epoch_*.pt \
  "$LOCAL_OUT/checkpoints/tf_exp01/" \
  --project="$PROJECT_ID" --zone="$ZONE"

# 회수 확인 후 VM 삭제 (부트 디스크 자동 삭제 확인)
gcloud compute instances delete "$VM_NAME" --project="$PROJECT_ID" --zone="$ZONE"

# 남은 VM·디스크가 0개인지 반드시 확인 (디스크만 남아도 과금됨!)
gcloud compute instances list --project="$PROJECT_ID"
gcloud compute disks list --project="$PROJECT_ID"
```
