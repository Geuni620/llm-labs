"""Training loop for Part 3 ModernGPT (PyTorch).

Features:
- AdamW(betas=(0.9, 0.95), weight_decay=0.1) with decay on 2D+ projections only
  (embeddings, norms, and biases excluded; weight-tied parameters deduplicated)
- Linear warmup + cosine learning rate decay
- CUDA bf16/fp16 autocast (fp32 on MPS/CPU) + gradient accumulation + grad clipping
- Training minimizes CE + z-loss; periodic validation evaluates pure CE (PPL & BPB)
- Atomic checkpoint saving (`last.pt`, `best.pt`) and exact `--resume` continuation
- Append-only JSONL metrics log (`logs/<run_name>/metrics.jsonl`)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Subset

from build_tokenizer import sha256_file
from data import IGNORE_INDEX, PackedBlockDataset, build_causal_paragraph_mask
from metrics import EvalMetrics, compute_eval_metrics, load_manifest_split
from model_tf import ModernGPT, TransformerConfig

EXP_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = EXP_DIR / "dataset"
DEFAULT_CHECKPOINTS_DIR = EXP_DIR / "checkpoints"
DEFAULT_LOGS_DIR = EXP_DIR / "logs"


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_arg)


def resolve_amp_dtype(dtype_arg: str, device: torch.device) -> torch.dtype:
    if dtype_arg == "fp32":
        return torch.float32
    if dtype_arg == "bf16":
        return torch.bfloat16
    if dtype_arg == "fp16":
        return torch.float16
    if dtype_arg == "auto":
        if device.type == "cuda":
            return (
                torch.bfloat16
                if torch.cuda.is_bf16_supported()
                else torch.float16
            )
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype_arg}")


def configure_optimizers(
    model: ModernGPT,
    lr: float,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    device_type: str = "cpu",
) -> torch.optim.AdamW:
    """Apply weight decay to 2D+ linear weights only (excluding embeddings, norms, biases)."""
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    seen_ids: set[int] = set()

    emb_param_id = id(model.tok_emb.weight)

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        pid = id(param)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)

        if pid == emb_param_id or param.ndim < 2 or "norm" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    use_fused = device_type == "cuda"
    return torch.optim.AdamW(
        param_groups,
        lr=lr,
        betas=betas,
        eps=eps,
        fused=use_fused,
    )


def get_cosine_lr(
    step: int,
    max_steps: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
) -> float:
    """1-indexed step linear warmup followed by cosine decay to `min_lr`."""
    if max_steps <= 1:
        return max_lr
    effective_warmup = min(warmup_steps, max(max_steps // 10, 1)) if warmup_steps > 0 else 0
    if effective_warmup > 0 and step <= effective_warmup:
        return max_lr * (step / effective_warmup)
    if step >= max_steps:
        return min_lr
    progress = (step - effective_warmup) / max(max_steps - effective_warmup, 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine * (max_lr - min_lr)


def atomic_torch_save(payload: dict[str, Any], path: Path, backup_previous: bool = False) -> None:
    """Write checkpoint to a temporary file then atomically rename (with optional previous backup)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(payload, tmp_path)
    if backup_previous and path.exists():
        prev_path = path.with_name(f"{path.stem}.previous{path.suffix}")
        os.replace(path, prev_path)
    os.replace(tmp_path, path)


@torch.no_grad()
def evaluate_dataset(
    model: ModernGPT,
    dataset: PackedBlockDataset,
    val_manifest: dict[str, Any],
    device: torch.device,
    amp_dtype: torch.dtype,
    batch_size: int = 32,
    max_blocks: int = 0,
) -> EvalMetrics:
    """Evaluate pure Cross-Entropy val PPL and BPB (z-loss strictly excluded)."""
    was_training = model.training
    model.eval()

    if max_blocks > 0 and max_blocks < len(dataset):
        eval_ds: Any = Subset(dataset, list(range(max_blocks)))
    else:
        eval_ds = dataset

    loader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    use_amp = device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16)

    ce_nll_sum = 0.0
    valid_targets = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        mask = build_causal_paragraph_mask(x)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            _, parts = model.forward_with_metrics(
                x, targets=y, attn_mask=mask, include_z_loss=False
            )
        ce_nll_sum += float(parts.ce_nll_sum.detach().float().item())
        valid_targets += parts.num_valid_targets

    if was_training:
        model.train()

    return compute_eval_metrics(
        ce_nll_sum=ce_nll_sum,
        evaluated_valid_targets=valid_targets,
        manifest_utf8_bytes=int(val_manifest["total_utf8_bytes"]),
        manifest_valid_targets=int(val_manifest["num_valid_targets"]),
    )


def build_epoch_permutation(num_blocks: int, seed: int, epoch: int) -> torch.Tensor:
    g = torch.Generator()
    g.manual_seed(seed + epoch * 1_000_003)
    return torch.randperm(num_blocks, generator=g)


def fetch_batch(
    dataset: PackedBlockDataset,
    perm: torch.Tensor,
    cursor: int,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Slice `batch_size` blocks from `perm` starting at `cursor`."""
    indices = perm[cursor : cursor + batch_size].tolist()
    xs, ys = zip(*(dataset[idx] for idx in indices))
    return torch.stack(xs), torch.stack(ys), cursor + len(indices)


class _TrainStepModule(torch.nn.Module):
    """Static-shape training forward+loss wrapper so torch.compile avoids graph breaks."""

    def __init__(self, model: ModernGPT, z_loss_coef: float) -> None:
        super().__init__()
        self.model = model
        self.z_loss_coef = float(z_loss_coef)

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.model.forward_features(x, attn_mask=attn_mask)
        logits = self.model.lm_head(h)
        flat_logits = logits.reshape(-1, logits.size(-1))
        flat_targets = y.reshape(-1)

        valid_mask = flat_targets.ne(IGNORE_INDEX)
        num_valid = valid_mask.sum()
        denom = num_valid.clamp_min(1)

        ce_nll_sum = torch.nn.functional.cross_entropy(
            flat_logits, flat_targets, ignore_index=IGNORE_INDEX, reduction="sum"
        )
        ce_loss = ce_nll_sum / denom

        if self.z_loss_coef > 0.0:
            lse = torch.logsumexp(flat_logits.float(), dim=-1)
            z_loss = ((lse * lse) * valid_mask.float()).sum() / denom
            z_loss = z_loss.to(ce_loss.dtype)
            total_loss = ce_loss + self.z_loss_coef * z_loss
        else:
            z_loss = ce_loss.new_zeros(())
            total_loss = ce_loss

        return total_loss, ce_nll_sum, z_loss, num_valid


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def train(args: argparse.Namespace) -> dict[str, Any]:
    device = resolve_device(args.device)
    amp_dtype = resolve_amp_dtype(args.dtype, device)
    use_amp = device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16)
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    train_bin = args.dataset_dir / "train.bin"
    val_bin = args.dataset_dir / "val.bin"
    manifest_path = args.dataset_dir / "manifest.json"
    val_manifest = load_manifest_split(manifest_path, "val")
    train_manifest = load_manifest_split(manifest_path, "train")

    train_ds = PackedBlockDataset(train_bin, block_size=args.block_size, use_cache=True)
    val_ds = PackedBlockDataset(val_bin, block_size=args.block_size, use_cache=True)

    blocks_per_step = args.batch_size * args.grad_accum
    steps_per_epoch = max(len(train_ds) // blocks_per_step, 1)
    max_steps = args.max_steps if args.max_steps > 0 else int(round(args.epochs * steps_per_epoch))

    cfg = TransformerConfig(
        vocab_size=args.vocab_size,
        block_size=args.block_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        tie_weights=not args.no_tie_weights,
        z_loss_coef=args.z_loss_coef,
    )

    model = ModernGPT(cfg).to(device)
    optimizer = configure_optimizers(
        model,
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
        device_type=device.type,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_step = 0
    epoch = 0
    cursor = 0
    best_val_ce = float("inf")

    ckpt_dir = args.checkpoints_dir / args.run_name
    log_path = args.logs_dir / args.run_name / "metrics.jsonl"

    if args.resume:
        resume_path = Path(args.resume)
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        saved_cfg = TransformerConfig(**ckpt["config"])
        if saved_cfg != cfg:
            cfg = saved_cfg
            model = ModernGPT(cfg).to(device)
            optimizer = configure_optimizers(
                model,
                lr=args.lr,
                weight_decay=args.weight_decay,
                betas=(0.9, 0.95),
                device_type=device.type,
            )
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scaler_state" in ckpt and use_scaler:
            scaler.load_state_dict(ckpt["scaler_state"])
        start_step = int(ckpt["step"])
        epoch = int(ckpt["epoch"])
        cursor = int(ckpt["block_cursor"])
        best_val_ce = float(ckpt.get("best_val_ce", float("inf")))
        print(
            f"[TRAIN] Resumed from {resume_path} | step={start_step} epoch={epoch} "
            f"cursor={cursor} best_val_ce={best_val_ce:.4f}"
        )

    raw_model = model
    train_step_mod: torch.nn.Module = _TrainStepModule(raw_model, cfg.z_loss_coef)
    if args.compile and device.type == "cuda":
        train_step_mod = torch.compile(train_step_mod)

    counts = raw_model.parameter_breakdown()
    dataset_hashes = {
        "manifest_sha256": sha256_file(manifest_path),
        "train_bin_sha256": train_manifest.get("sha256"),
        "val_bin_sha256": val_manifest.get("sha256"),
    }

    print(
        f"[TRAIN] run={args.run_name} | device={device} ({amp_dtype}) | "
        f"params={counts['total']:,} | train_blocks={len(train_ds):,} | "
        f"batch={args.batch_size}x{args.grad_accum}={blocks_per_step} | "
        f"steps={start_step}->{max_steps} (steps/ep={steps_per_epoch:,})"
    )

    perm = build_epoch_permutation(len(train_ds), args.seed, epoch)
    model.train()
    t_start = time.perf_counter()
    last_eval: EvalMetrics | None = None
    last_train_ce = float("nan")

    def save_ckpt(filename: str, cur_step: int, backup_previous: bool = False) -> Path:
        payload: dict[str, Any] = {
            "schema_version": 1,
            "run_name": args.run_name,
            "step": cur_step,
            "epoch": epoch,
            "block_cursor": cursor,
            "best_val_ce": best_val_ce,
            "config": asdict(cfg),
            "dataset_hashes": dataset_hashes,
            "model_state": raw_model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
        }
        if use_scaler:
            payload["scaler_state"] = scaler.state_dict()
        out = ckpt_dir / filename
        atomic_torch_save(payload, out, backup_previous=backup_previous)
        return out

    saved_epochs: set[int] = set(range(1, epoch + 1))
    last_completed_step = start_step
    stopped_by_wall_limit = False

    for step in range(start_step + 1, max_steps + 1):
        if args.max_wall_minutes > 0.0 and (time.perf_counter() - t_start) >= args.max_wall_minutes * 60.0:
            stopped_by_wall_limit = True
            elapsed_min = (time.perf_counter() - t_start) / 60.0
            print(
                f"[TRAIN] Reached --max-wall-minutes={args.max_wall_minutes:.1f} "
                f"(elapsed={elapsed_min:.2f}m) at step {last_completed_step}; stopping cleanly."
            )
            append_jsonl(
                log_path,
                {
                    "event": "wall_limit_stop",
                    "step": last_completed_step,
                    "epoch": round(epoch + cursor / len(train_ds), 4),
                    "elapsed_sec": round(time.perf_counter() - t_start, 2),
                    "max_wall_minutes": args.max_wall_minutes,
                },
            )
            break

        step_t0 = time.perf_counter()
        lr = get_cosine_lr(step, max_steps, args.lr, args.min_lr, args.warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)

        accum_ce_nll = 0.0
        accum_valid = 0
        accum_z_weighted = 0.0
        accum_total_loss = 0.0
        prev_epoch = epoch

        for _ in range(args.grad_accum):
            if cursor + args.batch_size > len(train_ds):
                epoch += 1
                cursor = 0
                perm = build_epoch_permutation(len(train_ds), args.seed, epoch)

            x, y, cursor = fetch_batch(train_ds, perm, cursor, args.batch_size)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            mask = build_causal_paragraph_mask(x)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                total_loss, ce_nll_sum, z_loss, num_valid_t = train_step_mod(x, y, mask)
                scaled_loss = total_loss / args.grad_accum

            if not torch.isfinite(scaled_loss):
                append_jsonl(
                    log_path,
                    {
                        "event": "anomaly",
                        "reason": "non_finite_loss",
                        "step": step,
                        "epoch": epoch,
                    },
                )
                raise RuntimeError(
                    f"Non-finite loss at step {step}; existing checkpoints in {ckpt_dir} were NOT overwritten."
                )

            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            n_valid = int(num_valid_t.detach().item())
            accum_ce_nll += float(ce_nll_sum.detach().float().item())
            accum_valid += n_valid
            accum_z_weighted += float(z_loss.detach().float().item()) * n_valid
            accum_total_loss += float(total_loss.detach().float().item()) / args.grad_accum

        if use_scaler:
            scaler.unscale_(optimizer)
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip).item()
        )
        if not math.isfinite(grad_norm):
            append_jsonl(
                log_path,
                {
                    "event": "anomaly",
                    "reason": "non_finite_grad_norm",
                    "step": step,
                    "epoch": epoch,
                },
            )
            raise RuntimeError(
                f"Non-finite grad_norm at step {step}; existing checkpoints in {ckpt_dir} were NOT overwritten."
            )
        if use_scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        last_completed_step = step

        step_dt = max(time.perf_counter() - step_t0, 1e-6)
        train_ce = accum_ce_nll / max(accum_valid, 1)
        train_z = accum_z_weighted / max(accum_valid, 1)
        last_train_ce = train_ce
        tok_per_sec = accum_valid / step_dt

        if step == start_step + 1 or step % args.log_interval == 0 or step == max_steps:
            rec = {
                "event": "train",
                "step": step,
                "epoch": round(epoch + cursor / len(train_ds), 4),
                "lr": lr,
                "train_total_loss": round(accum_total_loss, 6),
                "train_ce_loss": round(train_ce, 6),
                "train_z_loss": round(train_z, 6),
                "grad_norm": round(grad_norm, 4),
                "valid_targets": accum_valid,
                "tok_per_sec": round(tok_per_sec, 1),
                "elapsed_sec": round(time.perf_counter() - t_start, 2),
            }
            append_jsonl(log_path, rec)
            print(
                f"step {step:6d}/{max_steps} | ep {rec['epoch']:.3f} | lr {lr:.2e} | "
                f"ce {train_ce:.4f} | z {train_z:.2f} | grad {grad_norm:.2f} | "
                f"{tok_per_sec:,.0f} tok/s"
            )

        if args.eval_interval > 0 and (step % args.eval_interval == 0 or step == max_steps):
            em = evaluate_dataset(
                raw_model,
                val_ds,
                val_manifest,
                device=device,
                amp_dtype=amp_dtype,
                batch_size=args.eval_batch_size or args.batch_size,
                max_blocks=args.eval_blocks,
            )
            last_eval = em
            is_best = em.ce_loss < best_val_ce
            if is_best:
                best_val_ce = em.ce_loss
                save_ckpt("best.pt", step)
            save_ckpt("last.pt", step, backup_previous=True)

            val_rec = {
                "event": "val",
                "step": step,
                "scope": "full_validation" if args.eval_blocks == 0 else f"fixed_first_{args.eval_blocks}_blocks",
                "val_ce_loss": round(em.ce_loss, 6),
                "val_ppl": round(em.ppl, 4),
                "val_bpb": round(em.bpb, 6),
                "evaluated_valid_targets": em.evaluated_valid_targets,
                "target_coverage": round(em.target_coverage, 6),
                "is_best": is_best,
                "elapsed_sec": round(time.perf_counter() - t_start, 2),
            }
            append_jsonl(log_path, val_rec)
            print(
                f"  [VAL step {step}] ce={em.ce_loss:.4f} | ppl={em.ppl:.2f} | "
                f"bpb={em.bpb:.4f} | targets={em.evaluated_valid_targets:,} "
                f"{'(NEW BEST)' if is_best else ''}"
            )
        elif args.save_interval > 0 and step % args.save_interval == 0:
            save_ckpt("last.pt", step, backup_previous=True)

        # Immutable epoch-boundary & periodic step snapshots (saved after val so best_val_ce is current)
        if not args.no_save_epochs and epoch > prev_epoch and epoch not in saved_epochs:
            ep_path = save_ckpt(f"epoch_{epoch}.pt", step)
            saved_epochs.add(epoch)
            append_jsonl(
                log_path,
                {"event": "snapshot", "kind": "epoch", "epoch": epoch, "step": step, "file": ep_path.name},
            )
            print(f"  [SNAPSHOT] Saved epoch boundary -> {ep_path}")

        if args.snapshot_interval > 0 and step % args.snapshot_interval == 0:
            snap_path = save_ckpt(f"step_{step:06d}.pt", step)
            append_jsonl(
                log_path,
                {"event": "snapshot", "kind": "step", "step": step, "file": snap_path.name},
            )
            print(f"  [SNAPSHOT] Saved step snapshot -> {snap_path}")

    if stopped_by_wall_limit and last_completed_step > start_step:
        em = evaluate_dataset(
            raw_model,
            val_ds,
            val_manifest,
            device=device,
            amp_dtype=amp_dtype,
            batch_size=args.eval_batch_size or args.batch_size,
            max_blocks=args.eval_blocks,
        )
        last_eval = em
        is_best = em.ce_loss < best_val_ce
        if is_best:
            best_val_ce = em.ce_loss
            save_ckpt("best.pt", last_completed_step)
        append_jsonl(
            log_path,
            {
                "event": "val",
                "step": last_completed_step,
                "scope": "full_validation" if args.eval_blocks == 0 else f"fixed_first_{args.eval_blocks}_blocks",
                "val_ce_loss": round(em.ce_loss, 6),
                "val_ppl": round(em.ppl, 4),
                "val_bpb": round(em.bpb, 6),
                "evaluated_valid_targets": em.evaluated_valid_targets,
                "target_coverage": round(em.target_coverage, 6),
                "is_best": is_best,
                "elapsed_sec": round(time.perf_counter() - t_start, 2),
            },
        )
        print(
            f"  [VAL wall-stop step {last_completed_step}] ce={em.ce_loss:.4f} | "
            f"ppl={em.ppl:.2f} | bpb={em.bpb:.4f} {'(NEW BEST)' if is_best else ''}"
        )

    last_path = save_ckpt("last.pt", last_completed_step, backup_previous=True)
    return {
        "run_name": args.run_name,
        "final_step": last_completed_step,
        "stopped_by_wall_limit": stopped_by_wall_limit,
        "last_checkpoint": str(last_path),
        "best_checkpoint": str(ckpt_dir / "best.pt"),
        "log_path": str(log_path),
        "last_train_ce": last_train_ce,
        "best_val_ce": best_val_ce,
        "last_eval": asdict(last_eval) if last_eval is not None else None,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train ModernGPT on Part 3 BPE Korean Wiki.")
    p.add_argument("--run-name", type=str, default="tf_exp01")
    p.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    p.add_argument("--checkpoints-dir", type=Path, default=DEFAULT_CHECKPOINTS_DIR)
    p.add_argument("--logs-dir", type=Path, default=DEFAULT_LOGS_DIR)
    p.add_argument("--resume", type=str, default="")

    # Model hyperparameters (defaults match 33.83M exp01 recipe)
    p.add_argument("--vocab-size", type=int, default=32_768)
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--n-layers", type=int, default=12)
    p.add_argument("--n-heads", type=int, default=6)
    p.add_argument("--d-ff", type=int, default=1024)
    p.add_argument("--z-loss-coef", type=float, default=1e-4)
    p.add_argument("--no-tie-weights", action="store_true")

    # Optimization & schedule
    p.add_argument("--epochs", type=float, default=4.0)
    p.add_argument("--max-steps", type=int, default=0, help="If >0, overrides --epochs.")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)

    # Logging, eval & device
    p.add_argument("--log-interval", type=int, default=50)
    p.add_argument("--eval-interval", type=int, default=2000)
    p.add_argument("--eval-blocks", type=int, default=500, help="0 = full validation set.")
    p.add_argument("--eval-batch-size", type=int, default=0)
    p.add_argument("--save-interval", type=int, default=2000)
    p.add_argument(
        "--snapshot-interval",
        type=int,
        default=10000,
        help="Save immutable rollback snapshots step_XXXXXX.pt every N steps (0=off).",
    )
    p.add_argument(
        "--no-save-epochs",
        action="store_true",
        help="Disable immutable epoch_N.pt snapshots at epoch boundaries.",
    )
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--dtype", type=str, default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    p.add_argument("--compile", action="store_true")
    p.add_argument(
        "--max-wall-minutes",
        type=float,
        default=0.0,
        help="Hard wall-clock safety limit in minutes (0=disabled). Cleanly evaluates & saves before exit.",
    )
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    train(args)


if __name__ == "__main__":
    main()
