#!/usr/bin/env python3
"""QLoRA continued pretraining of a Qwen base model on the tunGPT forum corpus.

This is the GPT-4chan recipe, adapted: a plain causal-LM objective over
concatenated forum threads, one epoch, no instruction/SFT formatting.

Expected input (built by ``tools/build_lm_corpus.py``)::

    {"id": "123", "text": "<|thread|> forum=... title=...\\n<|post|> ...\\n<|end|>", ...}

The script adds the three markers as special tokens, packs the token stream into
fixed-length blocks, and trains a 4-bit QLoRA adapter. It works on a single
Kaggle T4/P100 (16 GB); see ``training/README.md`` for sizing advice.

Typical Kaggle run::

    python training/train_cpt_qlora.py \
        --model Qwen/Qwen3-4B-Base \
        --train-file /kaggle/input/tungpt-lm/train.jsonl \
        --val-file   /kaggle/input/tungpt-lm/val.jsonl \
        --output-dir /kaggle/working/qwen3-4b-tungpt-lora \
        --seq-len 2048 --per-device-batch-size 1 \
        --gradient-accumulation-steps 16 --learning-rate 1e-4

Nothing here downloads data or starts training by itself; it only runs when
invoked explicitly.
"""

from __future__ import annotations

import argparse
import inspect
import itertools
import json
import logging
import sys
from pathlib import Path
from typing import Any

log = logging.getLogger("train_cpt")

SPECIAL_TOKENS = ["<|thread|>", "<|post|>", "<|end|>"]


# --------------------------------------------------------------------------- args
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="QLoRA continued pretraining for Qwen on the tunGPT corpus"
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-4B-Base",
        help="Base (not instruct) checkpoint, e.g. Qwen/Qwen3-4B-Base",
    )
    parser.add_argument("--train-file", default="data/lm/train.jsonl")
    parser.add_argument("--val-file", default="data/lm/val.jsonl")
    parser.add_argument("--output-dir", default="out/qwen-tungpt-lora")
    parser.add_argument("--cache-dir", default=None, help="HF datasets cache dir")
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument(
        "--max-thread-tokens",
        type=int,
        default=8192,
        help="Truncate a single thread to this many tokens before packing",
    )
    parser.add_argument(
        "--max-train-tokens",
        type=int,
        default=0,
        help="Keep only the first N packed tokens (0 = all; useful for smoke runs)",
    )
    parser.add_argument("--per-device-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--eval-steps", type=int, default=500)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--target-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="Comma-separated LoRA target modules",
    )
    parser.add_argument(
        "--load-in-4bit",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use NF4 4-bit base weights (QLoRA). Disable for full-precision LoRA.",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--num-proc", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Checkpoint dir, or 'auto' to resume the latest one in --output-dir",
    )
    parser.add_argument("--report-to", default="none", help="none | wandb | tensorboard")
    parser.add_argument(
        "--merge",
        action="store_true",
        help="After training, merge the adapter into a float16 model (needs lots of RAM)",
    )
    parser.add_argument("--merged-dir", default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Tokenize a small sample, run a few steps and exit",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


# --------------------------------------------------------------------------- data
def _load_tokenizer(args: argparse.Namespace):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=args.trust_remote_code
    )
    added = tokenizer.add_special_tokens(
        {"additional_special_tokens": SPECIAL_TOKENS}
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    log.info(
        "Tokenizer loaded: vocab=%d (added %d special tokens), eos=%r pad=%r",
        len(tokenizer),
        added,
        tokenizer.eos_token,
        tokenizer.pad_token,
    )
    return tokenizer


def build_datasets(args: argparse.Namespace, tokenizer) -> tuple[Any, Any | None]:
    from datasets import load_dataset

    data_files = {"train": args.train_file}
    val_path = Path(args.val_file) if args.val_file else None
    use_val = bool(val_path and val_path.exists() and val_path.stat().st_size > 0)
    if use_val:
        data_files["validation"] = str(val_path)

    raw = load_dataset("json", data_files=data_files, cache_dir=args.cache_dir)
    if args.dry_run:
        for split in raw:
            raw[split] = raw[split].select(range(min(2000, len(raw[split]))))

    def tokenize(batch: dict[str, list[Any]]) -> dict[str, list[Any]]:
        return tokenizer(
            batch["text"],
            add_special_tokens=False,
            truncation=True,
            max_length=args.max_thread_tokens,
        )

    columns = raw["train"].column_names
    tokenized = raw.map(
        tokenize,
        batched=True,
        remove_columns=columns,
        num_proc=max(1, args.num_proc),
        desc="tokenize",
    )

    def group(batch: dict[str, list[Any]]) -> dict[str, list[Any]]:
        stream: list[int] = list(itertools.chain.from_iterable(batch["input_ids"]))
        total = (len(stream) // args.seq_len) * args.seq_len
        chunks = [
            stream[i : i + args.seq_len] for i in range(0, total, args.seq_len)
        ]
        return {
            "input_ids": chunks,
            "attention_mask": [[1] * args.seq_len for _ in chunks],
        }

    packed = tokenized.map(
        group,
        batched=True,
        num_proc=max(1, args.num_proc),
        desc="pack",
    )

    train = packed["train"]
    if args.max_train_tokens:
        keep = max(1, args.max_train_tokens // args.seq_len)
        train = train.select(range(min(keep, len(train))))
    val = packed.get("validation") if use_val else None
    if val is not None and len(val) == 0:
        val = None

    log.info(
        "Packed dataset: %d train blocks (%d tokens), %s validation blocks",
        len(train),
        len(train) * args.seq_len,
        len(val) if val is not None else 0,
    )
    return train, val


# --------------------------------------------------------------------------- model
def load_model(args: argparse.Namespace, tokenizer):
    import torch
    from transformers import AutoModelForCausalLM

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch_dtype = torch.bfloat16 if use_bf16 else torch.float16

    kwargs: dict[str, Any] = {
        "trust_remote_code": args.trust_remote_code,
        "torch_dtype": torch_dtype,
    }
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch_dtype,
        )
        kwargs["device_map"] = {"": torch.cuda.current_device()}
    else:
        kwargs["device_map"] = "auto"

    log.info("Loading %s (%s, 4bit=%s)", args.model, torch_dtype, args.load_in_4bit)
    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    model.resize_token_embeddings(len(tokenizer))
    model.config.use_cache = False

    if args.load_in_4bit:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=args.gradient_checkpointing
        )
    elif args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    return model


def attach_lora(args: argparse.Namespace, model):
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[m.strip() for m in args.target_modules.split(",") if m.strip()],
        # The special-token embeddings are new and randomly initialized, so they
        # must be saved and trained alongside the LoRA weights.
        modules_to_save=["embed_tokens", "lm_head"],
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model


def make_training_arguments(args: argparse.Namespace, has_eval: bool):
    from transformers import TrainingArguments

    import torch

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    kwargs: dict[str, Any] = dict(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        max_steps=args.max_steps,
        optim="paged_adamw_8bit" if args.load_in_4bit else "adamw_torch",
        gradient_checkpointing=args.gradient_checkpointing,
        bf16=use_bf16,
        fp16=not use_bf16,
        report_to=args.report_to,
        run_name=Path(args.output_dir).name,
        dataloader_num_workers=2,
        remove_unused_columns=False,
        seed=args.seed,
        ddp_find_unused_parameters=False,
    )
    if has_eval:
        kwargs["eval_strategy"] = "steps"
        kwargs["eval_steps"] = args.eval_steps
    else:
        kwargs["eval_strategy"] = "no"

    try:
        return TrainingArguments(**kwargs)
    except TypeError:
        # Older transformers used evaluation_strategy instead of eval_strategy.
        kwargs.pop("eval_strategy", None)
        kwargs["evaluation_strategy"] = "steps" if has_eval else "no"
        return TrainingArguments(**kwargs)


# --------------------------------------------------------------------------- merging
def merge_adapter(args: argparse.Namespace, tokenizer) -> None:
    """Merge the adapter into a float16 base model.

    This loads a second full copy of the base model on CPU, so it needs roughly
    ``2 x model_size`` RAM (≈10 GB for 4B, ≈18 GB for 8B). Kaggle's 13 GB RAM
    is enough for 4B only; skip merging there and keep the adapter instead.
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    merged_dir = args.merged_dir or (args.output_dir.rstrip("/\\") + "-merged")
    log.info("Merging adapter into %s (CPU, float16)", merged_dir)
    base = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        device_map="cpu",
        low_cpu_mem_usage=True,
        trust_remote_code=args.trust_remote_code,
    )
    base.resize_token_embeddings(len(tokenizer))
    merged = PeftModel.from_pretrained(base, args.output_dir).merge_and_unload()
    merged.save_pretrained(
        merged_dir, safe_serialization=True, max_shard_size="5GB"
    )
    tokenizer.save_pretrained(merged_dir)
    log.info("Merged model written to %s", merged_dir)


# --------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )

    import torch
    from transformers import DataCollatorForLanguageModeling, Trainer

    if not torch.cuda.is_available():
        log.warning(
            "No CUDA device detected. 4-bit QLoRA needs a GPU; use --no-load-in-4bit "
            "and expect very slow CPU training."
        )
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    tokenizer = _load_tokenizer(args)
    train, val = build_datasets(args, tokenizer)
    if args.dry_run:
        args.max_steps = min(args.max_steps if args.max_steps > 0 else 20, 20)
        args.save_steps = 20
        args.eval_steps = 20

    model = load_model(args, tokenizer)
    model = attach_lora(args, model)

    training_args = make_training_arguments(args, has_eval=val is not None)
    collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

    trainer_kwargs: dict[str, Any] = dict(
        model=model,
        args=training_args,
        train_dataset=train,
        eval_dataset=val,
        data_collator=collator,
    )
    # transformers >= 4.46 calls it processing_class; older versions tokenizer.
    if "processing_class" in inspect.signature(Trainer.__init__).parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = Trainer(**trainer_kwargs)

    resume = args.resume_from_checkpoint
    if resume and resume.lower() == "auto":
        resume = True
    log.info(
        "Training %s for %s epoch(s), effective batch %d x %d tokens",
        args.model,
        args.num_train_epochs,
        args.per_device_batch_size,
        args.gradient_accumulation_steps,
    )
    result = trainer.train(resume_from_checkpoint=resume or None)

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    import peft
    import transformers

    config = {
        "args": {k: v for k, v in vars(args).items()},
        "train_metrics": result.metrics,
        "train_blocks": len(train),
        "train_tokens": len(train) * args.seq_len,
        "val_blocks": len(val) if val is not None else 0,
        "versions": {
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "torch": torch.__version__,
        },
        "special_tokens": SPECIAL_TOKENS,
    }
    (Path(args.output_dir) / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    log.info("Adapter and tokenizer saved to %s", args.output_dir)

    if args.merge:
        merge_adapter(args, tokenizer)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
