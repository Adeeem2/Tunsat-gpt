"""Train a small decoder from scratch on tunGPT HDF5 token streams.

This is a thin, readable wrapper around the modern/classic models, optimizer,
LR schedules, checkpoint helpers and HDF5 batch loader from
``train-llm-from-scratch``.  It adds the pieces the original pretrain script
does not provide out of the box:

* fp16 autocast + GradScaler on T4 / GTX 1650 (``amp_dtype="fp16"``), as well
  as bf16 (Ampere+) and no autocast (``amp_dtype=null`` on CPU);
* ``epochs``-based step count derived from the real tokenized HDF5 size
  (or an explicit ``train_steps`` override);
* tokenizer metadata embedded in checkpoints so ``generate.py`` can decode
  samples without guessing;
* model-only milestone snapshots (``snapshots/step_XXXXXX.pt``) and a compact
  ``final_model.pt`` next to the resumable ``last.pt``;
* fixed-seed validation loss/perplexity and periodic prompt samples.

Run single GPU / CPU:
    python experiments/scratch_gpt/train.py --config experiments/scratch_gpt/configs/char_toy.json

Run on 2 GPUs (Kaggle T4 x2, or any 2 CUDA devices):
    torchrun --standalone --nproc_per_node=2 experiments/scratch_gpt/train.py \
        --config experiments/scratch_gpt/configs/option_b_40m.json

Resume:
    ... --resume experiments/scratch_gpt/runs/option_b_40m/last.pt

Any config field can be overridden after the config path, e.g.
``--train_steps 100 --batch_size 2 --out_dir /kaggle/working/pilot``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (  # noqa: E402
    TUNGPT_ROOT,
    add_repo_to_path,
    generate_continuation,
    load_prompts,
    load_tokenizer_file,
    repo_root_from_arg,
    resolve_tungpt_path,
    write_json,
)

try:
    from tqdm import tqdm  # noqa: F401  (kept so a broken install is noticed early)
except ImportError:  # pragma: no cover
    pass


DEFAULTS: dict[str, Any] = {
    # model
    "run_name": "scratch_gpt",
    "arch": "modern",
    "vocab_size": None,              # null = read from tokenizer.json
    "context_length": 1024,
    "n_embed": 512,
    "n_head": 8,
    "n_blocks": 8,
    "n_kv_head": 2,
    "ffn_hidden": None,              # null = 8/3 * n_embed rounded to 64 (1408 for 512)
    "attention": "gqa",
    "kv_latent_dim": None,
    "rope_theta": 10000.0,
    "qk_norm": True,
    "attn_gate": False,
    "sliding_window": None,
    "tie_embeddings": True,
    "n_experts": 0,
    "moe_top_k": 2,
    "n_shared_experts": 0,
    "dropout": 0.0,
    "norm_eps": 1e-6,
    "init_std": 0.02,
    # data
    "train_path": "experiments/scratch_gpt/data/bpe32k/train.h5",
    "val_path": "experiments/scratch_gpt/data/bpe32k/val.h5",
    "tokenizer_path": "experiments/scratch_gpt/data/bpe32k/tokenizer.json",
    # optimization / batch
    "batch_size": 4,
    "grad_accum": 8,
    "epochs": 2.0,
    "train_steps": None,             # null = epochs * floor(windows / global_batch_windows)
    "eval_steps": 500,
    "eval_iters": 25,
    "log_every": 20,
    "warmup_steps": None,            # null = round(warmup_frac * train_steps)
    "warmup_frac": 0.03,
    "optimizer": "adamw",
    "betas": [0.9, 0.95],
    "lr_schedule": "cosine",
    "lr": 0.0008,
    "min_lr": 0.00008,
    "weight_decay": 0.1,
    "grad_clip": 1.0,
    # runtime / precision
    "amp_dtype": "fp16",             # fp16 | bf16 | null/none
    "device": "auto",
    "seed": 1337,
    "compile": False,
    "gradient_checkpointing": False,
    # outputs
    "out_dir": "experiments/scratch_gpt/runs/option_b_40m",
    "out_ckpt": None,                # null = <out_dir>/last.pt
    "pretrained_ckpt": None,         # used by sft_train.py: base checkpoint to fine-tune
    "save_every": 500,
    "snapshot_every": 1000,
    "keep_last_n_snapshots": 2,
    "log_dir": None,                 # null = <out_dir>/logs
    "use_wandb": False,
    "wandb_project": "tungpt-scratch-gpt",
    # samples
    "prompt_file": None,
    "sample_every": 500,
    "sample_tokens": 100,
    "sample_temperature": 0.8,
    "sample_top_k": 50,
    "sample_top_p": 0.95,
    "sample_min_p": None,
    "sample_repetition_penalty": 1.15,
    "sample_frequency_penalty": 0.15,
    "sample_presence_penalty": 0.0,
    "sample_no_repeat_ngram_size": 3,
    "sample_loop_guard": True,
    "sample_loop_guard_repeats": 4,
}

BOOL_TRUE = {"1", "true", "yes", "on"}
BOOL_FALSE = {"0", "false", "no", "off"}


def coerce_override(key: str, raw: str, current: Any, default: Any) -> Any:
    if key == "amp_dtype":
        return None if raw.strip().lower() in {"none", "null", ""} else raw.strip()
    if isinstance(default, bool):
        low = raw.strip().lower()
        if low in BOOL_TRUE:
            return True
        if low in BOOL_FALSE:
            return False
        raise SystemExit(f"--{key} expects true/false, got {raw!r}")
    if isinstance(default, int) and not isinstance(default, bool):
        try:
            return int(raw)
        except ValueError as exc:
            raise SystemExit(f"--{key} expects an int, got {raw!r}") from exc
    if isinstance(default, float):
        try:
            return float(raw)
        except ValueError as exc:
            raise SystemExit(f"--{key} expects a float, got {raw!r}") from exc
    if isinstance(default, list):
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"--{key} expects JSON (e.g. '[0.9,0.95]'), got {raw!r}") from exc
        if not isinstance(value, list):
            raise SystemExit(f"--{key} expects a JSON list, got {raw!r}")
        return value
    if default is None:
        low = raw.strip().lower()
        if low in {"none", "null"}:
            return None
        if low in BOOL_TRUE | BOOL_FALSE:
            return low in BOOL_TRUE
        try:
            return json.loads(raw)
        except Exception:
            return raw
    return raw


def parse_overrides(tokens: list[str], cfg: dict[str, Any]) -> dict[str, Any]:
    i = 0
    while i < len(tokens):
        item = tokens[i]
        if not item.startswith("--"):
            raise SystemExit(f"unexpected extra argument: {item!r}")
        key = item[2:]
        if "=" in key:
            key, raw = key.split("=", 1)
        else:
            if i + 1 >= len(tokens):
                raise SystemExit(f"missing value for --{key}")
            raw = tokens[i + 1]
            i += 1
        if key not in DEFAULTS:
            close = [k for k in DEFAULTS if k == key]
            raise SystemExit(f"unknown config field --{key}" + (f" (did you mean {close[0]}?)" if close else ""))
        cfg[key] = coerce_override(key, raw, cfg.get(key), DEFAULTS[key])
        i += 1
    return cfg


def load_run_config(path: Path, overrides: list[str]) -> dict[str, Any]:
    if not path.exists():
        raise SystemExit(f"config file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise SystemExit(f"config must be a JSON object: {path}")
    unknown = sorted(k for k in raw if k not in DEFAULTS and not k.startswith("_"))
    if unknown:
        raise SystemExit(f"{path}: unknown config field(s): {', '.join(unknown)}")
    cfg = dict(DEFAULTS)
    cfg.update({k: v for k, v in raw.items() if not k.startswith("_")})
    cfg = parse_overrides(overrides, cfg)
    cfg["_config_path"] = str(path)
    return cfg


def autocast_context(amp_dtype: str | None, device: str):
    if amp_dtype in {"fp16", "bf16"} and str(device).startswith("cuda") and torch.cuda.is_available():
        dtype = torch.float16 if amp_dtype == "fp16" else torch.bfloat16
        return torch.autocast(device_type="cuda", dtype=dtype)
    return contextlib.nullcontext()


class _NoOpScaler:
    """Stand-in for GradScaler when fp16 is off (keeps the loop branches simple)."""

    def is_enabled(self) -> bool:
        return False

    def get_scale(self) -> float:
        return 1.0

    def scale(self, loss):
        return loss

    def unscale_(self, optimizer) -> None:
        pass

    def step(self, optimizer) -> None:
        optimizer.step()

    def update(self) -> None:
        pass

    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state) -> None:
        pass


def make_grad_scaler(enabled: bool):
    if not enabled:
        return _NoOpScaler()
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=True)
    return torch.cuda.amp.GradScaler(enabled=True)  # pragma: no cover - older torch


@torch.no_grad()
def estimate_val_loss(
    model: torch.nn.Module,
    val_path: Path,
    *,
    batch_size: int,
    context_length: int,
    device: str,
    amp_dtype: str | None,
    iters: int,
    seed: int = 9999,
) -> float:
    from data_loader.data_loader import get_batch_iterator

    model.eval()
    it = get_batch_iterator(str(val_path), batch_size, context_length, device=device, seed=seed)
    total = 0.0
    n = 0
    for _ in range(max(1, int(iters))):
        xb, yb = next(it)
        with autocast_context(amp_dtype, device):
            _, loss = model(xb, yb)
        total += float(loss.detach().float().item())
        n += 1
    model.train()
    return total / max(1, n)


def build_model_for_run(cfg: dict[str, Any], repo_root: Path) -> torch.nn.Module:
    from src.models.factory import build_model

    return build_model(cfg)


def save_stage(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    *,
    cfg_save: dict[str, Any],
    step: int,
    metrics: dict[str, Any],
    extra: dict[str, Any],
) -> None:
    from src.post_training.utils import save_stage_ckpt

    path.parent.mkdir(parents=True, exist_ok=True)
    save_stage_ckpt(
        str(path), model, optimizer,
        stage="pretrain", cfg=cfg_save, step=step, metrics=metrics, extra=extra,
    )


def prune_snapshots(snapshot_dir: Path, keep: int) -> None:
    if keep < 0:
        return
    files = sorted(snapshot_dir.glob("step_*.pt"))
    excess = len(files) - max(0, int(keep))
    for old in files[: max(0, excess)]:
        try:
            old.unlink()
        except OSError:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        add_help=True,
    )
    parser.add_argument("--config", required=True, help="path to a JSON run config")
    parser.add_argument("--resume", default=None, help="checkpoint to resume from (usually <out_dir>/last.pt)")
    parser.add_argument(
        "--resume_weights_only", action="store_true",
        help="load only model weights from --resume (fresh optimizer, step counter and data stream from step 0)",
    )
    parser.add_argument(
        "--reset_schedule", action="store_true",
        help="when resuming with optimizer state, restart warmup+LR schedule at the resume step",
    )
    parser.add_argument("--repo_root", default=None, help="path to train-llm-from-scratch (default: <tunGPT>/train-llm-from-scratch)")
    args, unknown = parser.parse_known_args()

    repo_root = repo_root_from_arg(args.repo_root)
    add_repo_to_path(repo_root)

    config_path = resolve_tungpt_path(args.config)
    cfg = load_run_config(config_path, unknown)

    from src.checkpoint import load_checkpoint, model_state_from_checkpoint
    from src.optim import build_optimizer, lr_at, set_lr
    from src.post_training.distributed import barrier, cleanup, ddp_setup, ddp_wrap, reduce_scalar
    from src.post_training.logging_utils import MetricsLogger
    from src.post_training.utils import set_seed, unwrap
    from data_loader.data_loader import get_batch_iterator

    import h5py

    # ------------------------------------------------------------------ data + tokenizer
    train_path = resolve_tungpt_path(cfg["train_path"])
    val_path = resolve_tungpt_path(cfg["val_path"])
    tokenizer_path = resolve_tungpt_path(cfg["tokenizer_path"])
    for label, p in (("train_path", train_path), ("val_path", val_path)):
        if not p.exists():
            raise SystemExit(f"{label} not found: {p}\nDid you run prepare_data.py first?")
    if not tokenizer_path.exists():
        raise SystemExit(f"tokenizer_path not found: {tokenizer_path}")

    tok = load_tokenizer_file(tokenizer_path, repo_root)
    if cfg.get("vocab_size") in (None, 0, "", "auto"):
        cfg["vocab_size"] = int(tok.n_vocab)
    else:
        cfg["vocab_size"] = int(cfg["vocab_size"])
        if int(tok.n_vocab) != cfg["vocab_size"]:
            raise SystemExit(
                f"config vocab_size={cfg['vocab_size']} but tokenizer {tokenizer_path} has "
                f"{tok.n_vocab} ids. Set vocab_size to null or fix the config."
            )

    with h5py.File(str(train_path), "r") as f:
        if "tokens" not in f:
            raise SystemExit(f"{train_path} has no 'tokens' dataset")
        n_train_tokens = int(f["tokens"].shape[0])
        attr_vocab = f["tokens"].attrs.get("vocab_size")
    with h5py.File(str(val_path), "r") as f:
        if "tokens" not in f:
            raise SystemExit(f"{val_path} has no 'tokens' dataset")
        n_val_tokens = int(f["tokens"].shape[0])
        val_attr_vocab = f["tokens"].attrs.get("vocab_size")
    if attr_vocab is not None and int(attr_vocab) != cfg["vocab_size"]:
        raise SystemExit(f"{train_path} vocab_size attr {int(attr_vocab)} != config {cfg['vocab_size']}")
    if val_attr_vocab is not None and int(val_attr_vocab) != cfg["vocab_size"]:
        raise SystemExit(f"{val_path} vocab_size attr {int(val_attr_vocab)} != config {cfg['vocab_size']}")

    ctx_len = int(cfg["context_length"])
    batch_size = int(cfg["batch_size"])
    grad_accum = int(cfg["grad_accum"])
    if batch_size <= 0 or grad_accum <= 0 or ctx_len <= 0:
        raise SystemExit("batch_size, grad_accum and context_length must be positive")
    if n_train_tokens <= ctx_len + 1:
        raise SystemExit(f"train token stream too short ({n_train_tokens} tokens for context_length={ctx_len})")

    # ------------------------------------------------------------------ DDP + device
    ctx = ddp_setup(cfg.get("device", "auto"))
    set_seed(int(cfg["seed"]) + ctx.rank)

    context_length = ctx_len
    tokens_per_step = batch_size * context_length * grad_accum * ctx.world_size

    explicit_steps = int(cfg.get("train_steps") or 0)
    if explicit_steps > 0:
        train_steps = explicit_steps
    else:
        n_examples = (n_train_tokens - 1) // context_length
        steps_per_epoch = n_examples // (batch_size * ctx.world_size * grad_accum)
        if steps_per_epoch <= 0:
            raise SystemExit(
                "dataset has fewer than one full training step; lower batch_size/context_length or use more data"
            )
        train_steps = max(1, int(math.floor(steps_per_epoch * float(cfg.get("epochs", 2.0)))))
    if train_steps <= 0:
        raise SystemExit("train_steps must be positive")

    requested_warmup_steps = cfg.get("warmup_steps")
    if requested_warmup_steps is None:
        warmup_steps = max(0, int(round(train_steps * float(cfg.get("warmup_frac", 0.03)))))
    else:
        warmup_steps = int(requested_warmup_steps)
    if warmup_steps < 0:
        raise SystemExit("warmup_steps must be >= 0")
    if float(cfg["min_lr"]) > float(cfg["lr"]):
        raise SystemExit("min_lr must be <= lr")
    if int(cfg["eval_iters"]) <= 0:
        raise SystemExit("eval_iters must be positive")
    if int(cfg["eval_steps"]) <= 0 or int(cfg["save_every"]) <= 0:
        raise SystemExit("eval_steps and save_every must be positive")

    cfg["train_steps"] = train_steps
    cfg["warmup_steps"] = warmup_steps

    # ------------------------------------------------------------------ model + optimizer
    device_type = str(ctx.device)
    amp_cfg = cfg.get("amp_dtype")
    if amp_cfg not in {None, "fp16", "bf16"}:
        raise SystemExit(f"amp_dtype must be fp16, bf16 or null; got {amp_cfg!r}")
    use_autocast = amp_cfg in {"fp16", "bf16"} and device_type.startswith("cuda") and torch.cuda.is_available()
    amp_dtype = amp_cfg if use_autocast else None
    use_fp16 = amp_dtype == "fp16"
    scaler = make_grad_scaler(use_fp16)

    model = build_model_for_run(cfg, repo_root)
    if cfg.get("gradient_checkpointing"):
        if not hasattr(model, "gradient_checkpointing"):
            raise SystemExit("this architecture does not support gradient_checkpointing")
        model.gradient_checkpointing = True

    resume_path = resolve_tungpt_path(args.resume) if args.resume else None
    resume_weights_only = bool(args.resume_weights_only)
    start_step = 0
    ck = None
    if resume_path is not None:
        if not resume_path.exists():
            raise SystemExit(f"resume checkpoint not found: {resume_path}")
        ck = load_checkpoint(str(resume_path), map_location="cpu")
        model.load_state_dict(model_state_from_checkpoint(ck))
        if not resume_weights_only:
            if "step" not in ck:
                raise SystemExit(f"resume checkpoint has no 'step' metadata: {resume_path}")
            start_step = int(ck.get("step", -1)) + 1

    model = model.to(ctx.device)
    if cfg.get("compile"):
        model = torch.compile(model)
    model = ddp_wrap(model, ctx)

    optimizer = build_optimizer(
        unwrap(model),
        cfg.get("optimizer", "adamw"),
        float(cfg["lr"]),
        float(cfg.get("weight_decay", 0.1)),
        betas=tuple(float(x) for x in cfg.get("betas", [0.9, 0.95])),
    )
    if ck is not None and not resume_weights_only:
        opt_state = ck.get("optimizer_state_dict")
        if opt_state:
            optimizer.load_state_dict(opt_state)
            if ctx.is_main:
                print(f"Loaded optimizer state from {resume_path}")
        elif ctx.is_main:
            print(f"WARNING: {resume_path} has no optimizer state; optimizer starts fresh")
        if ck.get("scaler_state_dict") is not None and use_fp16:
            scaler.load_state_dict(ck["scaler_state_dict"])
            if ctx.is_main:
                print(f"Loaded GradScaler state from {resume_path}")
        if ctx.is_main:
            print(f"Resumed model weights from {resume_path}; continuing at step {start_step}")
            if ck.get("world_size") not in (None, ctx.world_size):
                print(f"WARNING: checkpoint world_size={ck.get('world_size')} but current world_size={ctx.world_size}")
            if ck.get("train_steps") not in (None, train_steps):
                print(f"WARNING: checkpoint train_steps={ck.get('train_steps')} but current train_steps={train_steps}")
    elif ck is not None and ctx.is_main:
        print(f"Loaded model weights only from {resume_path}; fresh optimizer, schedule and data stream from step 0")

    # Optional LR schedule restart for continued pretraining: the warmup and cosine
    # run relative to the resume step over the remaining steps instead of step 0.
    schedule_offset = 0
    schedule_steps = train_steps
    if args.reset_schedule and start_step > 0:
        schedule_offset = start_step
        schedule_steps = max(1, train_steps - start_step)
        if requested_warmup_steps is None:
            warmup_steps = max(0, int(round(schedule_steps * float(cfg.get("warmup_frac", 0.03)))))
        cfg["warmup_steps"] = warmup_steps
    del ck

    n_params = sum(p.numel() for p in unwrap(model).parameters())
    out_dir = resolve_tungpt_path(cfg["out_dir"])
    last_path = resolve_tungpt_path(cfg["out_ckpt"]) if cfg.get("out_ckpt") else out_dir / "last.pt"
    snapshot_dir = out_dir / "snapshots"
    samples_dir = out_dir / "samples"
    log_dir = resolve_tungpt_path(cfg["log_dir"]) if cfg.get("log_dir") else out_dir / "logs"
    if ctx.is_main:
        out_dir.mkdir(parents=True, exist_ok=True)

    prompt_file = resolve_tungpt_path(cfg["prompt_file"]) if cfg.get("prompt_file") else None
    prompts = load_prompts(prompt_file) if prompt_file else []
    if prompt_file and not prompt_file.exists():
        raise SystemExit(f"prompt_file not found: {prompt_file}")

    if ctx.is_main:
        print(f"Model parameters: {n_params:,} (~{n_params / 1e6:.2f}M) | arch={cfg['arch']} | "
              f"vocab={cfg['vocab_size']} | ctx={context_length} | world_size={ctx.world_size}")
        print(f"Data: train={n_train_tokens:,} tokens ({train_path}); val={n_val_tokens:,} tokens")
        print(f"Schedule: steps={train_steps:,} warmup={warmup_steps:,} | effective batch "
              f"= {batch_size}*{grad_accum}*{ctx.world_size} seqs = {tokens_per_step:,} tok/step | "
              f"total seen ~{train_steps * tokens_per_step / 1e6:.1f}M tokens"
              f" ({train_steps * tokens_per_step / max(1, n_train_tokens):.2f} epochs)")
        print(f"Precision: amp_dtype={amp_dtype or 'fp32'} | device={ctx.device} | "
              f"GradScaler={'on' if scaler.is_enabled() else 'off'} | optimizer={cfg['optimizer']} | "
              f"lr={cfg['lr']} -> {cfg['min_lr']} ({cfg['lr_schedule']})")
        if schedule_offset:
            print(f"LR schedule reset at step {schedule_offset:,}: phase steps={schedule_steps:,} | "
                  f"warmup={warmup_steps:,} | lr={cfg['lr']} -> {cfg['min_lr']}")
        print(f"Outputs: last={last_path} | snapshots={snapshot_dir} | logs={log_dir}")
        if torch.cuda.is_available() and str(ctx.device).startswith("cuda"):
            print(f"CUDA device: {torch.cuda.get_device_name(torch.device(ctx.device))}")

    if start_step >= train_steps:
        if ctx.is_main:
            print(f"Nothing to train: checkpoint already finished step {start_step - 1} of {train_steps}. "
                  "Raise --train_steps to continue.")
        cleanup(ctx)
        return

    logger = None
    if ctx.is_main:
        logger_cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
        logger = MetricsLogger(
            "pretrain", str(log_dir),
            use_wandb=bool(cfg.get("use_wandb", False)),
            wandb_project=str(cfg.get("wandb_project", "tungpt-scratch-gpt")),
            config=logger_cfg, run_name=str(cfg.get("run_name", "scratch_gpt")),
        )
        write_json(out_dir / "run_config.json", logger_cfg)
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        samples_dir.mkdir(parents=True, exist_ok=True)

    # Checkpoint metadata: include the tokenizer spec so generation is self-contained.
    cfg_save = {k: v for k, v in cfg.items() if not k.startswith("_")}
    cfg_save["tokenizer"] = tok.to_dict()
    cfg_save["tokenizer_path"] = str(tokenizer_path)
    base_extra = {
        "tokenizer_path": str(tokenizer_path),
        "tokens_per_step": int(tokens_per_step),
        "train_steps": int(train_steps),
        "warmup_steps": int(warmup_steps),
        "world_size": int(ctx.world_size),
        "amp_dtype": amp_dtype,
        "n_train_tokens": int(n_train_tokens),
    }

    def checkpoint_extra(scaler_state: bool) -> dict[str, Any]:
        extra = dict(base_extra)
        if scaler_state and scaler.is_enabled():
            extra["scaler_state_dict"] = scaler.state_dict()
        return extra

    batch_iter = get_batch_iterator(
        str(train_path), batch_size, context_length, device=ctx.device,
        seed=int(cfg["seed"]), skip_batches=start_step * grad_accum,
        rank=ctx.rank, world_size=ctx.world_size,
    )

    model.train()
    log_start_step = start_step
    log_start_time = time.perf_counter()
    accum_loss = float("nan")
    last_eval: dict[str, float] = {}
    last_snapshot_step = -1

    for step in range(start_step, train_steps):
        lr = lr_at(
            cfg.get("lr_schedule", "cosine"), step - schedule_offset,
            warmup_steps=warmup_steps, max_steps=schedule_steps,
            lr=float(cfg["lr"]), min_lr=float(cfg["min_lr"]),
        )
        set_lr(optimizer, lr)

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for micro in range(grad_accum):
            xb, yb = next(batch_iter)
            sync = (micro == grad_accum - 1) or not ctx.enabled
            no_sync = model.no_sync() if (ctx.enabled and not sync) else contextlib.nullcontext()
            with no_sync, autocast_context(amp_dtype, ctx.device):
                _, loss = model(xb, yb)
                loss = loss / grad_accum
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            accum_loss += float(loss.detach().float().item())

        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        is_final = step == train_steps - 1

        # ---- logging
        if ctx.is_main and (((step + 1) % int(cfg["log_every"]) == 0) or is_final):
            now = time.perf_counter()
            n_logged = step - log_start_step + 1
            elapsed = max(1e-9, now - log_start_time)
            tok_s = n_logged * tokens_per_step / elapsed
            tokens_seen = (step + 1) * tokens_per_step
            scale = float(scaler.get_scale()) if scaler.is_enabled() else 1.0
            print(f"step {step + 1}/{train_steps} | loss {accum_loss:.4f} | lr {lr:.2e} | "
                  f"{tok_s:,.0f} tok/s | seen {tokens_seen / 1e6:.1f}M | scale {scale:.0f}")
            if logger:
                logger.log(step, {
                    "train_loss": accum_loss,
                    "lr": lr,
                    "tok_per_s": tok_s,
                    "tokens_seen": tokens_seen,
                    "grad_scale": scale,
                })
            log_start_step = step + 1
            log_start_time = now

        # ---- eval + periodic samples
        do_eval = is_final or ((step + 1) % int(cfg["eval_steps"]) == 0)
        if do_eval:
            val_loss = estimate_val_loss(
                model, val_path,
                batch_size=batch_size, context_length=context_length,
                device=ctx.device, amp_dtype=amp_dtype,
                iters=int(cfg["eval_iters"]), seed=9999,
            )
            val_loss = reduce_scalar(val_loss, ctx)
            val_ppl = math.exp(min(val_loss, 50.0))
            last_eval = {"val_loss": val_loss, "val_ppl": val_ppl}
            if ctx.is_main:
                print(f"  [eval] step {step + 1} | val_loss {val_loss:.4f} | val_ppl {val_ppl:,.1f}")
                if logger:
                    logger.log(step, last_eval)

        # ---- checkpointing + snapshots
        do_save = is_final or ((step + 1) % int(cfg["save_every"]) == 0)
        if do_save and ctx.is_main:
            metrics = {"train_loss": accum_loss, "lr": lr, **last_eval}
            save_stage(
                last_path, model, optimizer,
                cfg_save=cfg_save, step=step, metrics=metrics,
                extra=checkpoint_extra(scaler_state=True),
            )
            print(f"  saved resumable checkpoint -> {last_path} (step {step + 1}/{train_steps})")

            snapshot_every = int(cfg.get("snapshot_every") or 0)
            do_snapshot = is_final or (snapshot_every > 0 and (step + 1) % snapshot_every == 0)
            if do_snapshot:
                snapshot_path = (out_dir / "final_model.pt") if is_final else (snapshot_dir / f"step_{step:06d}.pt")
                save_stage(
                    snapshot_path, model, None,
                    cfg_save=cfg_save, step=step, metrics=metrics,
                    extra=checkpoint_extra(scaler_state=False),
                )
                print(f"  saved model-only snapshot -> {snapshot_path}")
                last_snapshot_step = step
                if not is_final:
                    prune_snapshots(snapshot_dir, int(cfg.get("keep_last_n_snapshots", 2)))

        if ctx.is_main and prompts and int(cfg.get("sample_every") or 0) > 0:
            sample_every = int(cfg["sample_every"])
            if is_final or (step + 1) % sample_every == 0:
                sample_path = samples_dir / f"step_{step + 1:06d}.txt"
                lines = [f"# step {step + 1} | val_loss {last_eval.get('val_loss', float('nan')):.4f}"]
                raw_model = unwrap(model)
                try:
                    for pi, prompt in enumerate(prompts):
                        for si in range(2):
                            cont = generate_continuation(
                                raw_model, tok, prompt,
                                max_new_tokens=int(cfg["sample_tokens"]),
                                temperature=float(cfg["sample_temperature"]),
                                top_k=int(cfg["sample_top_k"]) if cfg.get("sample_top_k") is not None else None,
                                top_p=float(cfg["sample_top_p"]) if cfg.get("sample_top_p") is not None else None,
                                min_p=float(cfg["sample_min_p"]) if cfg.get("sample_min_p") is not None else None,
                                repetition_penalty=float(cfg["sample_repetition_penalty"]),
                                frequency_penalty=float(cfg["sample_frequency_penalty"]),
                                presence_penalty=float(cfg["sample_presence_penalty"]),
                                no_repeat_ngram_size=int(cfg["sample_no_repeat_ngram_size"]) or None,
                                loop_guard=bool(cfg["sample_loop_guard"]),
                                loop_guard_repeats=int(cfg["sample_loop_guard_repeats"]),
                            )
                            lines.append(f"\n--- prompt {pi + 1} sample {si + 1} ---\n{prompt}{cont}\n")
                except Exception as exc:  # sampling must never kill training
                    lines.append(f"\n[sampling failed: {type(exc).__name__}: {exc}]")
                sample_path.write_text("".join(lines), encoding="utf-8")
                print(f"  wrote samples -> {sample_path}")

        if do_eval or do_save:
            barrier(ctx)

    if ctx.is_main:
        if logger:
            logger.log(train_steps - 1, {"done": 1, **last_eval})
            logger.close()
        print(f"\nDone. Resumable checkpoint: {last_path}")
        print(f"Final model-only checkpoint: {out_dir / 'final_model.pt'}")
        print(f"Logs: {log_dir}")
    cleanup(ctx)


if __name__ == "__main__":
    main()
