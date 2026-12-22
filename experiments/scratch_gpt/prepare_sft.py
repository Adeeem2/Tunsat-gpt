"""Tokenize chat/SFT conversations into packed HDF5 token+loss-mask rows.

Input JSONL records can be either::

    {"messages": [
        {"role": "system", "content": "..."},
        {"role": "user", "content": "..."},
        {"role": "assistant", "content": "..."}
    ]}

or the shorthand ``{"prompt": "...", "response": "..."}`` /
``{"question": "...", "answer": "..."}``.

Every conversation is rendered with the tunGPT chat template::

    <|system|>{system}<|end|><|user|>{user}<|end|><|assistant|>{answer}<|end|>

The loss mask is 1 only on assistant content tokens and the assistant's closing
``<|end|>`` token.  Examples are concatenated and sliced into fixed-length
``context_length`` rows; each row is a full training sequence, so batching is
simply row sampling (see ``sft_train.py``).  Rows the model trains on are packed
independently per row -- no cross-row attention, exactly like pretraining.

Example::

    python experiments/scratch_gpt/prepare_sft.py \
        --tokenizer_path experiments/scratch_gpt/data/clean_32k/tokenizer.json \
        --train_jsonl data/sft/train.jsonl \
        --val_jsonl data/sft/val.jsonl \
        --out_dir experiments/scratch_gpt/data/clean_32k \
        --context_length 2048
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (  # noqa: E402
    DEFAULT_CHAT_SYSTEM_PROMPT,
    TUNGPT_ROOT,
    add_repo_to_path,
    encode_chat,
    load_tokenizer_file,
    repo_root_from_arg,
    resolve_cli_path,
    resolve_tungpt_path,
    write_json,
)

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **kwargs):  # type: ignore
        return iterable


VALID_ROLES = {"system", "user", "assistant"}


def normalize_conversation(
    record: dict[str, Any],
    *,
    system_prompt: str | None,
) -> list[dict[str, str]] | None:
    """Convert one JSONL record into ordered role/content messages."""
    raw_messages = record.get("messages")
    messages: list[dict[str, str]] = []
    if isinstance(raw_messages, list):
        for item in raw_messages:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role") or "").strip().lower()
            content = item.get("content")
            if role not in VALID_ROLES or not isinstance(content, str):
                continue
            content = content.strip()
            if content:
                messages.append({"role": role, "content": content})
    else:
        user = record.get("prompt", record.get("question", record.get("user")))
        assistant = record.get("response", record.get("answer", record.get("assistant")))
        if isinstance(user, str) and user.strip() and isinstance(assistant, str) and assistant.strip():
            system = record.get("system")
            if isinstance(system, str) and system.strip():
                messages.append({"role": "system", "content": system.strip()})
            messages.append({"role": "user", "content": user.strip()})
            messages.append({"role": "assistant", "content": assistant.strip()})

    if not any(m["role"] == "assistant" for m in messages):
        return None
    if system_prompt and not any(m["role"] == "system" for m in messages):
        messages.insert(0, {"role": "system", "content": system_prompt})
    return messages


def iter_chat_records(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                doc = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(doc, dict):
                yield doc


class PackedSftWriter:
    """Stream tokenized examples into a packed (rows, context_length) HDF5 file."""

    def __init__(self, path: Path, *, context_length: int, flush_rows: int = 256) -> None:
        import h5py

        self.h5py = h5py
        self.path = path
        self.context_length = int(context_length)
        self.flush_rows = max(1, int(flush_rows))
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = h5py.File(str(path), "w")
        self.tokens_ds = self.fh.create_dataset(
            "tokens",
            shape=(0, self.context_length),
            maxshape=(None, self.context_length),
            dtype="i4",
            chunks=(min(self.flush_rows, 256), self.context_length),
        )
        self.mask_ds = self.fh.create_dataset(
            "loss_mask",
            shape=(0, self.context_length),
            maxshape=(None, self.context_length),
            dtype="i1",
            chunks=(min(self.flush_rows, 256), self.context_length),
        )
        self._ids: list[int] = []
        self._mask: list[int] = []
        self._pending_tokens: list[np.ndarray] = []
        self._pending_masks: list[np.ndarray] = []
        self.n_rows = 0
        self.n_examples = 0
        self.n_tokens = 0
        self.n_masked = 0

    def add(self, ids: list[int], mask: list[int]) -> None:
        self._ids.extend(ids)
        self._mask.extend(mask)
        self.n_examples += 1
        self.n_tokens += len(ids)
        self.n_masked += sum(mask)
        ctx = self.context_length
        while len(self._ids) >= ctx:
            self._pending_tokens.append(np.asarray(self._ids[:ctx], dtype=np.int32))
            self._pending_masks.append(np.asarray(self._mask[:ctx], dtype=np.int8))
            del self._ids[:ctx]
            del self._mask[:ctx]
            if len(self._pending_tokens) >= self.flush_rows:
                self._flush()

    def _flush(self) -> None:
        if not self._pending_tokens:
            return
        arr_t = np.stack(self._pending_tokens, axis=0)
        arr_m = np.stack(self._pending_masks, axis=0)
        n = arr_t.shape[0]
        start = self.n_rows
        end = start + n
        self.tokens_ds.resize(end, axis=0)
        self.mask_ds.resize(end, axis=0)
        self.tokens_ds[start:end] = arr_t
        self.mask_ds[start:end] = arr_m
        self.n_rows = end
        self._pending_tokens.clear()
        self._pending_masks.clear()

    def close(self, attrs: dict[str, Any]) -> dict[str, Any]:
        self._flush()
        for key, value in attrs.items():
            self.tokens_ds.attrs[key] = value
            self.mask_ds.attrs[key] = value
        self.fh.close()
        return {
            "rows": int(self.n_rows),
            "examples": int(self.n_examples),
            "tokens": int(self.n_tokens),
            "masked_tokens": int(self.n_masked),
        }


def encode_split(
    tok: Any,
    jsonl_path: Path,
    out_h5: Path,
    *,
    context_length: int,
    system_prompt: str | None,
    max_examples: int = 0,
    desc: str,
) -> dict[str, Any]:
    writer = PackedSftWriter(out_h5, context_length=context_length)
    counters = {
        "records": 0,
        "kept": 0,
        "skipped_bad": 0,
        "skipped_too_long": 0,
        "skipped_short": 0,
    }
    stats: dict[str, Any]
    try:
        for record in tqdm(iter_chat_records(jsonl_path), desc=f"  sft {desc}", unit="ex", mininterval=2.0):
            counters["records"] += 1
            if max_examples and counters["kept"] >= max_examples:
                break
            messages = normalize_conversation(record, system_prompt=system_prompt)
            if messages is None:
                counters["skipped_bad"] += 1
                continue
            ids, mask = encode_chat(tok, messages)
            if len(ids) > context_length:
                counters["skipped_too_long"] += 1
                continue
            if len(ids) < 2 or sum(mask) <= 0:
                counters["skipped_short"] += 1
                continue
            writer.add(ids, mask)
            counters["kept"] += 1
    finally:
        attrs = {
            "vocab_size": int(tok.n_vocab),
            "tokenizer_type": str(tok.to_dict().get("type", "unknown")),
            "context_length": int(context_length),
            "source": str(jsonl_path),
        }
        stats = writer.close(attrs)
    stats.update(counters)
    return stats


def main() -> None:
    data_dir = SCRIPT_DIR / "data" / "clean_32k"
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo_root", default=None, help="path to train-llm-from-scratch")
    p.add_argument("--tokenizer_path", default=str(data_dir / "tokenizer.json"))
    p.add_argument("--train_jsonl", default="data/sft/train.jsonl")
    p.add_argument("--val_jsonl", default="data/sft/val.jsonl")
    p.add_argument("--out_dir", default=str(data_dir))
    p.add_argument("--context_length", type=int, default=2048)
    p.add_argument(
        "--system_prompt",
        default=DEFAULT_CHAT_SYSTEM_PROMPT,
        help="Prepended to conversations that have no system message (pass '' to disable)",
    )
    p.add_argument("--max_train_examples", type=int, default=0, help="0 = all (useful for smoke tests)")
    p.add_argument("--max_val_examples", type=int, default=0, help="0 = all")
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    repo_root = repo_root_from_arg(args.repo_root)
    add_repo_to_path(repo_root)
    train_jsonl = resolve_tungpt_path(args.train_jsonl)
    val_jsonl = resolve_tungpt_path(args.val_jsonl)
    out_dir = resolve_cli_path(args.out_dir)
    assert out_dir is not None
    tok_path = resolve_tungpt_path(args.tokenizer_path)
    for label, path in (("train_jsonl", train_jsonl), ("val_jsonl", val_jsonl), ("tokenizer", tok_path)):
        if not path.exists():
            raise SystemExit(f"{label} not found: {path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer_file(tok_path, repo_root)
    print(f"Tokenizer: {tok_path} | vocab={tok.n_vocab:,} | chat specials")
    print(f"Train convs: {train_jsonl}\nVal convs:   {val_jsonl}\nOut dir:     {out_dir}")

    t0 = time.perf_counter()
    train_stats = encode_split(
        tok, train_jsonl, out_dir / "sft_train.h5",
        context_length=int(args.context_length),
        system_prompt=args.system_prompt or None,
        max_examples=int(args.max_train_examples),
        desc="train",
    )
    val_stats = encode_split(
        tok, val_jsonl, out_dir / "sft_val.h5",
        context_length=int(args.context_length),
        system_prompt=args.system_prompt or None,
        max_examples=int(args.max_val_examples),
        desc="val",
    )
    meta = {
        "tokenizer_path": str(tok_path),
        "vocab_size": int(tok.n_vocab),
        "context_length": int(args.context_length),
        "system_prompt": args.system_prompt,
        "seed": int(args.seed),
        "train_jsonl": str(train_jsonl),
        "val_jsonl": str(val_jsonl),
        "train": train_stats,
        "val": val_stats,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "outputs": {
            "train_h5": str(out_dir / "sft_train.h5"),
            "val_h5": str(out_dir / "sft_val.h5"),
        },
    }
    write_json(out_dir / "sft_prep_meta.json", meta)

    for name in ("train", "val"):
        s = meta[name]
        print(
            f"  {name}: {s['rows']:,} packed rows from {s['kept']:,} convs | "
            f"{s['tokens']:,} tokens ({s['masked_tokens']:,} assistant targets) | "
            f"skipped={s['skipped_bad'] + s['skipped_too_long'] + s['skipped_short']}"
        )
    print(f"\nWrote {out_dir / 'sft_train.h5'}, {out_dir / 'sft_val.h5'} and sft_prep_meta.json")
    print("Next: train SFT with configs/option_b_64m_sft.json")


if __name__ == "__main__":
    main()
