# GCP 서울 L4 GPU 학습 실행 런북 (`part3/02_exp-scaling-and-temp`)

남은 크레딧(`₩9,800.41`) 안에서 **하드 예산 상한 `₩8,000` 이하**로 `Tiny (8.95M)` + `Large (90.38M)` 스케일링·과적합·온도 스윕을 안전하게 완료하고 VM·디스크 0개 삭제까지 마무리하는 절차입니다.

---

## 0. 로컬 사전 검증 (비용 ₩0)
- `01_exp-ko-wiki-tf` 단위 테스트 **16/16 통과**
- `02_exp-scaling-and-temp` 단위 테스트 **3/3 통과**
- `run_preset.py` 실데이터 CLI 스모크 테스트 (`tiny` 학습→`best/last` 평가→온도 스윕 + `large` 파일럿) 통과
- 기존 `Medium (33.83M)` 온도 스윕 (`reports/temp_sweep_medium.md`, 90샘플) 완료
- 독립 번들(`/tmp/part3_exp02_bundle.tar.gz`) 압축 해제 드라이런 통과

---

## 1. 업로드 번들 생성 (`part3` 기준 상대 경로 유지, ~265 MB)
```bash
cd /Users/geuni/Desktop/hong-labs/part3
tar -czf /tmp/part3_exp02_bundle.tar.gz \
  01_exp-ko-wiki-tf/requirements.txt \
  01_exp-ko-wiki-tf/src \
  01_exp-ko-wiki-tf/tokenizer \
  01_exp-ko-wiki-tf/dataset \
  02_exp-scaling-and-temp/src \
  02_exp-scaling-and-temp/tests
ls -lh /tmp/part3_exp02_bundle.tar.gz
```

---

## 2. 서울 L4 VM 생성 (`tf-exp02-l4`)
```bash
PROJECT_ID=nplm-gpu-20261212
ZONE=asia-northeast3-a
VM_NAME=tf-exp02-l4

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
  --boot-disk-auto-delete \
  --metadata=install-nvidia-driver=True
```

---

## 3. 전송 · 환경 설치 · 500스텝 파일럿 속도 측정
```bash
gcloud compute scp --quiet /tmp/part3_exp02_bundle.tar.gz "$VM_NAME":~/ --project="$PROJECT_ID" --zone="$ZONE"
```
VM 내부:
```bash
mkdir -p ~/part3 && tar -xzf ~/part3_exp02_bundle.tar.gz -C ~/part3
sudo apt-get update -qq && sudo apt-get install -y -qq python3.12-dev
python3 -m pip install --break-system-packages -q "tokenizers>=0.20,<1.0" pytest
python3 ~/part3/01_exp-ko-wiki-tf/src/verify_dataset.py

# 500스텝 --compile 파일럿 (Tiny & Large 실측 속도 · VRAM · 예산 검증)
python3 ~/part3/02_exp-scaling-and-temp/src/run_preset.py --preset tiny --mode pilot --epochs 4 --compile
python3 ~/part3/02_exp-scaling-and-temp/src/run_preset.py --preset large --mode pilot --epochs 4 --compile
```
* 두 파일럿의 합산 예상 비용이 **₩8,000 이하**이면 `Large 4에폭`, 초과 예상 시 `Large 3에폭`으로 자동 조정.

---

## 4. `tmux` 본 학습 + 자동 평가/온도 스윕
```bash
# Tiny (8.95M) 4에폭 + Full Val (best & last) + 20프롬프트 + 온도 스윕
python3 -u ~/part3/02_exp-scaling-and-temp/src/run_preset.py \
  --preset tiny --mode train --epochs 4 --compile --max-wall-minutes 90

# Large (90.38M) 3~4에폭 + Full Val (best & last) + 20프롬프트 + 온도 스윕
python3 -u ~/part3/02_exp-scaling-and-temp/src/run_preset.py \
  --preset large --mode train --epochs 4 --compile --max-wall-minutes 270
```

---

## 5. 결과 회수 & VM 완전 삭제 검증 (5종 0개 확인)
```bash
gcloud compute instances delete tf-exp02-l4 --project=nplm-gpu-20261212 --zone=asia-northeast3-a --quiet
gcloud compute instances list --project=nplm-gpu-20261212
gcloud compute disks list --project=nplm-gpu-20261212
gcloud compute addresses list --project=nplm-gpu-20261212
gcloud compute snapshots list --project=nplm-gpu-20261212
gcloud storage buckets list --project=nplm-gpu-20261212
```
