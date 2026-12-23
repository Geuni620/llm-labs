"""Unified runner for Part 3 Exp 02 (`tiny` / `large` pilot, full training, eval, prompts, temp sweep).

Ensures identical dataset, tokenizer, architecture recipe, and safe budget guardrails
across presets without error-prone manual CLI flags on the GPU VM.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

EXP02_DIR = Path(__file__).resolve().parents[1]
EXP01_DIR = EXP02_DIR.parent / "01_exp-ko-wiki-tf"
EXP01_SRC = EXP01_DIR / "src"

if str(EXP02_DIR / "src") not in sys.path:
    sys.path.insert(0, str(EXP02_DIR / "src"))

from presets import PRESETS, SHARED_DATASET_DIR, SHARED_TOKENIZER_PATH  # noqa: E402


def run_cmd(cmd: list[str], cwd: Path) -> None:
    print(f"\n[RUN] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


def summarize_pilot(log_path: Path, target_epochs: float, hourly_krw: float = 1350.0) -> dict:
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    trains = [r for r in rows if r["event"] == "train"]
    vals = [r for r in rows if r["event"] == "val"]

    def by_step(items: list[dict], step: int) -> dict:
        return min(items, key=lambda r: abs(r["step"] - step))

    s50 = by_step(trains, 50)
    s200 = by_step(trains, 200)
    s300 = by_step(trains, 300)
    s450 = by_step(trains, 450)
    dt1 = (s200["elapsed_sec"] - s50["elapsed_sec"]) / max(s200["step"] - s50["step"], 1)
    dt2 = (s450["elapsed_sec"] - s300["elapsed_sec"]) / max(s450["step"] - s300["step"], 1)
    dt_step = (dt1 + dt2) / 2.0

    eval_dt = 0.0
    if vals:
        v0 = vals[0]
        t_before = by_step(trains, v0["step"])
        eval_dt = max(v0["elapsed_sec"] - t_before["elapsed_sec"], 0.0)

    steps_per_ep = 25_579
    total_steps = int(round(target_epochs * steps_per_ep))
    n_evals = total_steps // 2000 + 1
    total_sec = total_steps * dt_step + n_evals * eval_dt + 90.0
    total_hr = total_sec / 3600.0
    last_val = vals[-1] if vals else {}
    return {
        "steady_ms_per_step": round(dt_step * 1000.0, 2),
        "val_500blk_sec": round(eval_dt, 2),
        "target_epochs": target_epochs,
        "total_steps": total_steps,
        "eta_hours": round(total_hr, 2),
        "eta_minutes": round(total_sec / 60.0, 1),
        "est_cost_krw": round(total_hr * hourly_krw),
        "pilot_final_val_ce": last_val.get("val_ce_loss"),
        "pilot_final_val_bpb": last_val.get("val_bpb"),
        "pilot_last_grad_norm": trains[-1]["grad_norm"] if trains else None,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Run Exp 02 preset pilot or full train+eval pipeline.")
    p.add_argument("--preset", type=str, required=True, choices=["tiny", "medium", "large"])
    p.add_argument("--mode", type=str, required=True, choices=["pilot", "train", "eval-only"])
    p.add_argument("--epochs", type=float, default=4.0)
    p.add_argument("--max-steps", type=int, default=0, help="Override steps (e.g., 500 for pilot).")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=0.0, help="Override preset default_lr if >0.")
    p.add_argument("--min-lr", type=float, default=0.0, help="Override preset default_min_lr if >0.")
    p.add_argument("--log-interval", type=int, default=100)
    p.add_argument("--eval-interval", type=int, default=2000)
    p.add_argument("--eval-blocks", type=int, default=500)
    p.add_argument("--snapshot-interval", type=int, default=20000)
    p.add_argument("--max-wall-minutes", type=float, default=0.0)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--run-name", type=str, default="")
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--eval-max-blocks", type=int, default=0, help="0 = full val (51,501 blocks).")
    p.add_argument("--skip-prompts", action="store_true")
    p.add_argument("--skip-temp-sweep", action="store_true")
    p.add_argument("--dataset-dir", type=Path, default=SHARED_DATASET_DIR)
    p.add_argument("--tokenizer", type=Path, default=SHARED_TOKENIZER_PATH)
    p.add_argument("--checkpoints-dir", type=Path, default=EXP02_DIR / "checkpoints")
    p.add_argument("--logs-dir", type=Path, default=EXP02_DIR / "logs")
    p.add_argument("--reports-dir", type=Path, default=EXP02_DIR / "reports")
    args = p.parse_args()

    preset = PRESETS[args.preset]
    lr = args.lr if args.lr > 0 else preset.default_lr
    min_lr = args.min_lr if args.min_lr > 0 else preset.default_min_lr
    run_name = args.run_name or (f"{preset.run_name}_pilot" if args.mode == "pilot" else preset.run_name)

    py = sys.executable

    if args.mode in ("pilot", "train"):
        max_steps = args.max_steps if args.max_steps > 0 else (500 if args.mode == "pilot" else 0)
        log_interval = 50 if args.mode == "pilot" else args.log_interval
        eval_interval = 250 if args.mode == "pilot" else args.eval_interval
        snap_interval = 0 if args.mode == "pilot" else args.snapshot_interval

        train_cmd = [
            py, "-u", str(EXP01_SRC / "train.py"),
            "--run-name", run_name,
            "--dataset-dir", str(args.dataset_dir),
            "--checkpoints-dir", str(args.checkpoints_dir),
            "--logs-dir", str(args.logs_dir),
            "--vocab-size", "32768",
            "--block-size", "256",
            "--d-model", str(preset.d_model),
            "--n-layers", str(preset.n_layers),
            "--n-heads", str(preset.n_heads),
            "--d-ff", str(preset.d_ff),
            "--z-loss-coef", "1e-4",
            "--epochs", str(args.epochs),
            "--max-steps", str(max_steps),
            "--batch-size", str(args.batch_size),
            "--grad-accum", str(args.grad_accum),
            "--lr", str(lr),
            "--min-lr", str(min_lr),
            "--warmup-steps", str(preset.warmup_steps),
            "--log-interval", str(log_interval),
            "--eval-interval", str(eval_interval),
            "--eval-blocks", str(args.eval_blocks),
            "--save-interval", str(eval_interval),
            "--snapshot-interval", str(snap_interval),
            "--device", args.device,
            "--max-wall-minutes", str(args.max_wall_minutes),
        ]
        if args.compile:
            train_cmd.append("--compile")
        if args.resume:
            train_cmd.extend(["--resume", args.resume])
        if args.mode == "pilot":
            train_cmd.append("--no-save-epochs")

        t0 = time.perf_counter()
        run_cmd(train_cmd, cwd=EXP02_DIR)
        elapsed = time.perf_counter() - t0
        print(f"[DONE {args.mode}] preset={preset.name} run={run_name} wall={elapsed:.1f}s")

        if args.mode == "pilot":
            log_path = args.logs_dir / run_name / "metrics.jsonl"
            summary = summarize_pilot(log_path, target_epochs=args.epochs)
            out_json = args.reports_dir / f"pilot_{preset.name}.json"
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"[PILOT SUMMARY {preset.name}] {json.dumps(summary, ensure_ascii=False)}")
            return

    # Full evaluation + 20-prompt suite + temperature sweep on best.pt (and last.pt if distinct)
    best_ckpt = args.checkpoints_dir / run_name / "best.pt"
    last_ckpt = args.checkpoints_dir / run_name / "last.pt"
    args.reports_dir.mkdir(parents=True, exist_ok=True)

    run_cmd(
        [
            py, "-u", str(EXP01_SRC / "eval.py"),
            str(best_ckpt),
            "--dataset-dir", str(args.dataset_dir),
            "--split", "val",
            "--batch-size", "64",
            "--max-blocks", str(args.eval_max_blocks),
            "--device", args.device,
            "--out-json", str(args.reports_dir / f"eval_{run_name}_best.json"),
        ],
        cwd=EXP02_DIR,
    )

    # Also evaluate last.pt if it exists (to explicitly capture best.pt != last.pt on overfitting!)
    if last_ckpt.exists():
        run_cmd(
            [
                py, "-u", str(EXP01_SRC / "eval.py"),
                str(last_ckpt),
                "--dataset-dir", str(args.dataset_dir),
                "--split", "val",
                "--batch-size", "64",
                "--max-blocks", str(args.eval_max_blocks),
                "--device", args.device,
                "--out-json", str(args.reports_dir / f"eval_{run_name}_last.json"),
            ],
            cwd=EXP02_DIR,
        )

    if not args.skip_prompts:
        run_cmd(
            [
                py, "-u", str(EXP01_SRC / "eval_prompts.py"),
                str(best_ckpt),
                "--tokenizer", str(args.tokenizer),
                "--samples-per-prompt", "3",
                "--max-new-tokens", "200",
                "--temperature", "0.8",
                "--top-k", "50",
                "--seed", "0",
                "--device", args.device,
                "--out-dir", str(args.reports_dir),
                "--prefix", f"prompts_{run_name}_best",
            ],
            cwd=EXP02_DIR,
        )

    if not args.skip_temp_sweep:
        run_cmd(
            [
                py, "-u", str(EXP02_DIR / "src" / "temp_sweep.py"),
                str(best_ckpt),
                "--label", f"{preset.name}",
                "--tokenizer", str(args.tokenizer),
                "--seeds-per-prompt", "2",
                "--max-new-tokens", "120",
                "--top-k", "50",
                "--seed", "100",
                "--device", args.device,
                "--out-dir", str(args.reports_dir),
                "--prefix", f"temp_sweep_{preset.name}",
            ],
            cwd=EXP02_DIR,
        )


if __name__ == "__main__":
    main()
