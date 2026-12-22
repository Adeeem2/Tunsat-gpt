"""Supervised fine-tuning (SFT) for the tunGPT from-scratch decoder.

Loads a base checkpoint (e.g. the 64M base model), trains on packed chat HDF5
rows with a prompt-masked loss (loss is computed only on assistant content and
its closing ``<|end|>`` token), and saves chat checkpoints that use the same
embedded tokenizer/generation format as ``train.py``.

Dataset rows come from ``prepare_sft.py`` (``tokens`` + ``loss_mask`` datasets).
Tokenization uses the tunGPT chat template::

    <|system|>...<|end|><|user|>...<|end|><|assistant|>...<|end|>

Single GPU / CPU::

    python experiments/scratch_gpt/sft_train.py \
        --config experiments/scratch_gpt/configs/option_b_64m_sft.json

2 GPUs (Kaggle T4 x2)::

    torchrun --standalone --nproc_per_node=2 \
        experiments/scratch_gpt/sft_train.py \
        --config experiments/scratch_gpt/configs/option_b_64m_sft.json

Resume an interrupted SFT run with ``--resume <out_dir>/last.pt``.  Any config
field can be overridden after ``--config`` (``--lr 5e-5 --epochs 2`` etc.).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train as base_train  # noqa: E402
from common import (  # noqa: E402
    add_repo_to_path,
    generate_chat,
    load_prompts,
    load_tokenizer_file,
    repo_root_from_arg,
    resolve_tungpt_path,
    write_json,
)

DEFAULTS: dict[str, Any] = {
    **base_train.DEFAULTS,
    "pretrained_ckpt": "experiments/scratch_gpt/runs/option_b_64m/final_model.pt",
    "train_path": "experiments/scratch_gpt/data/clean_32k/sft_train.h5",
    "val_path": "experiments/scratch_gpt/data/clean_32k/sft_val.h5",
    "tokenizer_path": "experiments/scratch_gpt/data/clean_32k/tokenizer.json",
    "out_dir": "experiments/scratch_gpt/runs/option_b_64m_sft",
    "lr": 0.0001,
    "min_lr": 0.00001,
    "epochs": 3.0,
    "sample_temperature": 0.6,
    "sample_tokens": 160,
    "prompt_file": "experiments/scratch_gpt/prompts/option_b_chat_prompts.json",
}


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
            raise SystemExit(f"unknown config field --{key}")
        cfg[key] = base_train.coerce_override(key, raw, cfg.get(key), DEFAULTS[key])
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


def get_sft_batch_iterator(
    data_path: Path,
    batch_size: int,
    *,
    device: str,
    seed: int,
    skip_batches: int = 0,
    rank: int = 0,
    world_size: int = 1,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield ``(tokens, loss_mask)`` batches from packed SFT HDF5 rows."""
    import h5py
    import numpy as np

    rng = np.random.default_rng(seed)
    global_batch = batch_size * world_size

    with h5py.File(str(data_path), "r") as fh:
        tokens = fh["tokens"]
        masks = fh["loss_mask"]
        n_rows = int(tokens.shape[0])
        rng_idxs = np.arange(n_rows)
        rng.shuffle(rng_idxs)
        counter = 0
        to_skip = int(skip_batches)
        while True:
            if counter + global_batch > n_rows and counter > 0:
                rng.shuffle(rng_idxs)
                counter = 0
            if to_skip > 0:
                counter += global_batch
                to_skip -= 1
                continue
            start = counter + rank * batch_size
            chosen = np.sort(rng_idxs[start : start + batch_size])
            tk = torch.tensor(np.asarray(tokens[chosen]), dtype=torch.long, device=device)
            mk = torch.tensor(np.asarray(masks[chosen]), dtype=torch.long, device=device)
            counter += global_batch
            yield tk, mk


@torch.no_grad()
def estimate_sft_val_loss(
    model: torch.nn.Module,
    val_path: Path,
    *,
    batch_size: int,
    device: str,
    amp_dtype: str | None,
    iters: int,
    seed: int = 9999,
) -> float:
    import h5py
    import numpy as np

    from src.post_training.sft import count_targets, sft_loss

    with h5py.File(str(val_path), "r") as fh:
        tokens = fh["tokens"]
        masks = fh["loss_mask"]
        n_rows = int(tokens.shape[0])
        if n_rows <= 0:
            return float("nan")
        rng = np.random.default_rng(seed)
        idxs = rng.permutation(n_rows)
        model.eval()
        total = 0.0
        total_targets = 0.0
        for start in range(0, min(n_rows, max(1, int(iters)) * batch_size), batch_size):
            chosen = np.sort(idxs[start : start + batch_size])
            if len(chosen) == 0:
                break
            tk = torch.tensor(np.asarray(tokens[chosen]), dtype=torch.long, device=device)
            mk = torch.tensor(np.asarray(masks[chosen]), dtype=torch.long, device=device)
            with base_train.autocast_context(amp_dtype, device):
                logits, _ = model(tk)
                loss = sft_loss(logits, tk, mk)
            n_targets = max(1, count_targets(mk))
            total += float(loss.detach().float().item()) * n_targets
            total_targets += n_targets
        model.train()
        return total / max(1.0, total_targets)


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
        stage="sft", cfg=cfg_save, step=step, metrics=metrics, extra=extra,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        add_help=True,
    )
    parser.add_argument("--config", required=True, help="path to a JSON SFT run config")
    parser.add_argument("--init_from", default=None, help="base checkpoint (default: config pretrained_ckpt)")
    parser.add_argument("--resume", default=None, help="resume an interrupted SFT run from <out_dir>/last.pt")
    parser.add_argument("--repo_root", default=None, help="path to train-llm-from-scratch")
    args, unknown = parser.parse_known_args()

    repo_root = repo_root_from_arg(args.repo_root)
    add_repo_to_path(repo_root)

    config_path = resolve_tungpt_path(args.config)
    cfg = load_run_config(config_path, unknown)

    from src.checkpoint import load_checkpoint, model_state_from_checkpoint
    from src.optim import build_optimizer, lr_at, set_lr
    from src.post_training.distributed import barrier, cleanup, ddp_setup, ddp_wrap, reduce_scalar
    from src.post_training.logging_utils import MetricsLogger
    from src.post_training.sft import count_targets, sft_loss
    from src.post_training.utils import moe_balance_loss, set_seed, unwrap

    import h5py

    train_path = resolve_tungpt_path(cfg["train_path"])
    val_path = resolve_tungpt_path(cfg["val_path"])
    tokenizer_path = resolve_tungpt_path(cfg["tokenizer_path"])
    for label, p in (("train_path", train_path), ("val_path", val_path)):
        if not p.exists():
            raise SystemExit(f"{label} not found: {p}\nDid you run prepare_sft.py first?")
    if not tokenizer_path.exists():
        raise SystemExit(f"tokenizer_path not found: {tokenizer_path}")

    tok = load_tokenizer_file(tokenizer_path, repo_root)
    if cfg.get("vocab_size") in (None, 0, "", "auto"):
        cfg["vocab_size"] = int(tok.n_vocab)
    else:
        cfg["vocab_size"] = int(cfg["vocab_size"])
        if int(tok.n_vocab) != cfg["vocab_size"]:
            raise SystemExit(
                f"config vocab_size={cfg['vocab_size']} but tokenizer {tokenizer_path} has {tok.n_vocab} ids"
            )

    with h5py.File(str(train_path), "r") as fh:
        for key in ("tokens", "loss_mask"):
            if key not in fh:
                raise SystemExit(f"{train_path} has no {key!r} dataset")
        n_rows = int(fh["tokens"].shape[0])
        row_len = int(fh["tokens"].shape[1])
        attr_vocab = fh["tokens"].attrs.get("vocab_size")
    with h5py.File(str(val_path), "r") as fh:
        for key in ("tokens", "loss_mask"):
            if key not in fh:
                raise SystemExit(f"{val_path} has no {key!r} dataset")
        n_val_rows = int(fh["tokens"].shape[0])
        val_row_len = int(fh["tokens"].shape[1])
    if attr_vocab is not None and int(attr_vocab) != cfg["vocab_size"]:
        raise SystemExit(f"{train_path} vocab_size attr {int(attr_vocab)} != config {cfg['vocab_size']}")

    ctx_len = int(cfg["context_length"])
    if row_len != ctx_len or val_row_len != ctx_len:
        raise SystemExit(
            f"SFT rows are {row_len}/{val_row_len} tokens but context_length={ctx_len}; "
            "re-run prepare_sft.py with the same --context_length"
        )
    batch_size = int(cfg["batch_size"])
    grad_accum = int(cfg["grad_accum"])
    if batch_size <= 0 or grad_accum <= 0 or ctx_len <= 0:
        raise SystemExit("batch_size, grad_accum and context_length must be positive")
    if n_rows <= 0:
        raise SystemExit(f"{train_path} has zero rows")

    ctx = ddp_setup(cfg.get("device", "auto"))
    set_seed(int(cfg["seed"]) + ctx.rank)

    tokens_per_step = batch_size * ctx_len * grad_accum * ctx.world_size
    explicit_steps = int(cfg.get("train_steps") or 0)
    if explicit_steps > 0:
        train_steps = explicit_steps
    else:
        steps_per_epoch = n_rows // (batch_size * ctx.world_size * grad_accum)
        if steps_per_epoch <= 0:
            raise SystemExit("SFT dataset has fewer than one full step; lower batch_size/grad_accum or add data")
        train_steps = max(1, int(math.floor(steps_per_epoch * float(cfg.get("epochs", 3.0)))))
    requested_warmup_steps = cfg.get("warmup_steps")
    if requested_warmup_steps is None:
        warmup_steps = max(0, int(round(train_steps * float(cfg.get("warmup_frac", 0.03)))))
    else:
        warmup_steps = int(requested_warmup_steps)
    if float(cfg["min_lr"]) > float(cfg["lr"]):
        raise SystemExit("min_lr must be <= lr")
    if int(cfg["eval_iters"]) <= 0:
        raise SystemExit("eval_iters must be positive")
    if int(cfg["eval_steps"]) <= 0 or int(cfg["save_every"]) <= 0:
        raise SystemExit("eval_steps and save_every must be positive")
    cfg["train_steps"] = train_steps
    cfg["warmup_steps"] = warmup_steps

    device_type = str(ctx.device)
    amp_cfg = cfg.get("amp_dtype")
    if amp_cfg not in {None, "fp16", "bf16"}:
        raise SystemExit(f"amp_dtype must be fp16, bf16 or null; got {amp_cfg!r}")
    use_autocast = amp_cfg in {"fp16", "bf16"} and device_type.startswith("cuda") and torch.cuda.is_available()
    amp_dtype = amp_cfg if use_autocast else None
    use_fp16 = amp_dtype == "fp16"
    scaler = base_train.make_grad_scaler(use_fp16)

    model = base_train.build_model_for_run(cfg, repo_root)
    if cfg.get("gradient_checkpointing"):
        if not hasattr(model, "gradient_checkpointing"):
            raise SystemExit("this architecture does not support gradient_checkpointing")
        model.gradient_checkpointing = True

    resume_path = resolve_tungpt_path(args.resume) if args.resume else None
    init_path = resolve_tungpt_path(args.init_from or cfg.get("pretrained_ckpt"))
    start_step = 0
    ck = None
    if resume_path is not None:
        if not resume_path.exists():
            raise SystemExit(f"resume checkpoint not found: {resume_path}")
        ck = load_checkpoint(str(resume_path), map_location="cpu")
        model.load_state_dict(model_state_from_checkpoint(ck))
        if "step" not in ck:
            raise SystemExit(f"resume checkpoint has no step metadata: {resume_path}")
        start_step = int(ck.get("step", -1)) + 1
    elif init_path is None or not init_path.exists():
        raise SystemExit(
            f"base checkpoint not found: {init_path}\n"
            "Train the base model first or pass --init_from /path/to/final_model.pt"
        )
    else:
        ck_base = load_checkpoint(str(init_path), map_location="cpu")
        model.load_state_dict(model_state_from_checkpoint(ck_base))
        del ck_base
        if ctx.is_main:
            print(f"Loaded base model weights from {init_path}; fresh SFT optimizer/schedule from step 0")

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
    if ck is not None:
        opt_state = ck.get("optimizer_state_dict")
        if opt_state:
            optimizer.load_state_dict(opt_state)
        if ck.get("scaler_state_dict") is not None and use_fp16:
            scaler.load_state_dict(ck["scaler_state_dict"])
        if ctx.is_main:
            print(f"Resumed SFT from {resume_path}; continuing at step {start_step}")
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
        print(f"SFT model parameters: {n_params:,} (~{n_params / 1e6:.2f}M) | vocab={cfg['vocab_size']} | "
              f"ctx={ctx_len} | world_size={ctx.world_size}")
        print(f"Data: train={n_rows:,} packed rows | val={n_val_rows:,} packed rows")
        print(f"Schedule: steps={train_steps:,} warmup={warmup_steps:,} | effective batch "
              f"= {batch_size}*{grad_accum}*{ctx.world_size} rows = {tokens_per_step:,} tok/step | "
              f"~{train_steps * tokens_per_step / 1e6:.1f}M tokens seen")
        print(f"Precision: amp_dtype={amp_dtype or 'fp32'} | device={ctx.device} | "
              f"lr={cfg['lr']} -> {cfg['min_lr']} ({cfg['lr_schedule']})")
        print(f"Outputs: last={last_path} | snapshots={snapshot_dir} | logs={log_dir}")

    if start_step >= train_steps:
        if ctx.is_main:
            print(f"Nothing to train: checkpoint already finished step {start_step - 1} of {train_steps}.")
        cleanup(ctx)
        return

    logger = None
    if ctx.is_main:
        logger_cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
        logger = MetricsLogger(
            "sft", str(log_dir),
            use_wandb=bool(cfg.get("use_wandb", False)),
            wandb_project=str(cfg.get("wandb_project", "tungpt-scratch-gpt")),
            config=logger_cfg, run_name=str(cfg.get("run_name", "option_b_64m_sft")),
        )
        write_json(out_dir / "run_config.json", logger_cfg)
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        samples_dir.mkdir(parents=True, exist_ok=True)

    cfg_save = {k: v for k, v in cfg.items() if not k.startswith("_")}
    cfg_save["tokenizer"] = tok.to_dict()
    cfg_save["tokenizer_path"] = str(tokenizer_path)
    cfg_save["stage"] = "sft"
    base_extra = {
        "tokenizer_path": str(tokenizer_path),
        "tokens_per_step": int(tokens_per_step),
        "train_steps": int(train_steps),
        "warmup_steps": int(warmup_steps),
        "world_size": int(ctx.world_size),
        "amp_dtype": amp_dtype,
        "n_train_rows": int(n_rows),
        "init_from": str(init_path) if init_path else None,
    }

    def checkpoint_extra(scaler_state: bool) -> dict[str, Any]:
        extra = dict(base_extra)
        if scaler_state and scaler.is_enabled():
            extra["scaler_state_dict"] = scaler.state_dict()
        return extra

    batch_iter = get_sft_batch_iterator(
        train_path, batch_size, device=ctx.device,
        seed=int(cfg["seed"]), skip_batches=start_step * grad_accum,
        rank=ctx.rank, world_size=ctx.world_size,
    )

    model.train()
    log_start_step = start_step
    log_start_time = time.perf_counter()
    accum_loss = float("nan")
    last_eval: dict[str, float] = {}

    for step in range(start_step, train_steps):
        lr = lr_at(
            cfg.get("lr_schedule", "cosine"), step,
            warmup_steps=warmup_steps, max_steps=train_steps,
            lr=float(cfg["lr"]), min_lr=float(cfg["min_lr"]),
        )
        set_lr(optimizer, lr)

        optimizer.zero_grad(set_to_none=True)
        micro_batches = [next(batch_iter) for _ in range(grad_accum)]
        n_local = float(sum(count_targets(mask) for _, mask in micro_batches))
        n_global = reduce_scalar(n_local, ctx, average=False)
        denom = max(n_global, 1.0) / (ctx.world_size if ctx.enabled else 1)
        ce_sum = 0.0
        for micro, (tk, mk) in enumerate(micro_batches):
            sync = (micro == grad_accum - 1) or not ctx.enabled
            no_sync = model.no_sync() if (ctx.enabled and not sync) else contextlib.nullcontext()
            with no_sync, base_train.autocast_context(amp_dtype, ctx.device):
                logits, _ = model(tk)
                ce = sft_loss(logits, tk, mk, num_tokens=denom)
                loss = ce + moe_balance_loss(model) / grad_accum
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            ce_sum += float(ce.detach().float().item()) * denom
        accum_loss = ce_sum / max(n_local, 1.0)

        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        is_final = step == train_steps - 1
        if ctx.is_main and (((step + 1) % int(cfg["log_every"]) == 0) or is_final):
            now = time.perf_counter()
            n_logged = step - log_start_step + 1
            elapsed = max(1e-9, now - log_start_time)
            tok_s = n_logged * tokens_per_step / elapsed
            scale = float(scaler.get_scale()) if scaler.is_enabled() else 1.0
            print(f"step {step + 1}/{train_steps} | loss {accum_loss:.4f} | lr {lr:.2e} | "
                  f"{tok_s:,.0f} tok/s | scale {scale:.0f}")
            if logger:
                logger.log(step, {
                    "train_loss": accum_loss,
                    "lr": lr,
                    "tok_per_s": tok_s,
                    "tokens_seen": (step + 1) * tokens_per_step,
                    "grad_scale": scale,
                })
            log_start_step = step + 1
            log_start_time = now

        do_eval = is_final or ((step + 1) % int(cfg["eval_steps"]) == 0)
        if do_eval:
            val_loss = estimate_sft_val_loss(
                model, val_path,
                batch_size=batch_size, device=ctx.device, amp_dtype=amp_dtype,
                iters=int(cfg["eval_iters"]), seed=9999,
            )
            val_loss = reduce_scalar(val_loss, ctx)
            val_ppl = math.exp(min(val_loss, 50.0))
            last_eval = {"val_loss": val_loss, "val_ppl": val_ppl}
            if ctx.is_main:
                print(f"  [eval] step {step + 1} | val_loss {val_loss:.4f} | val_ppl {val_ppl:,.1f}")
                if logger:
                    logger.log(step, last_eval)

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
                if not is_final:
                    base_train.prune_snapshots(snapshot_dir, int(cfg.get("keep_last_n_snapshots", 2)))

        if ctx.is_main and prompts and int(cfg.get("sample_every") or 0) > 0:
            sample_every = int(cfg["sample_every"])
            if is_final or (step + 1) % sample_every == 0:
                sample_path = samples_dir / f"step_{step + 1:06d}.txt"
                lines = [f"# step {step + 1} | val_loss {last_eval.get('val_loss', float('nan')):.4f}"]
                raw_model = unwrap(model)
                try:
                    for pi, question in enumerate(prompts):
                        answer = generate_chat(
                            raw_model, tok, question,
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
                        lines.append(f"\n--- question {pi + 1} ---\n{question}\n--- answer ---\n{answer}\n")
                except Exception as exc:
                    lines.append(f"\n[sampling failed: {type(exc).__name__}: {exc}]")
                sample_path.write_text("".join(lines), encoding="utf-8")
                print(f"  wrote samples -> {sample_path}")

        if do_eval or do_save:
            barrier(ctx)

    if ctx.is_main:
        if logger:
            logger.log(train_steps - 1, {"done": 1, **last_eval})
            logger.close()
        print(f"\nDone SFT. Resumable checkpoint: {last_path}")
        print(f"Final model-only checkpoint: {out_dir / 'final_model.pt'}")
        print(f"Logs: {log_dir}")
    cleanup(ctx)


if __name__ == "__main__":
    main()
