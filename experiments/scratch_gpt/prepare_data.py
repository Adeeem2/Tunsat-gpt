"""Prepare HDF5 token streams for the from-scratch tunGPT experiment.

Two modes:

    char   Train a tiny character-level tokenizer on a uniformly shuffled slice
           of data/lm_clean/train.jsonl and write train.h5 / val.h5 for the toy model.
    bpe    Train our own 32k byte-level BPE (train-llm-from-scratch's
           BPETokenizer) on a uniformly shuffled sample of the full corpus,
           then tokenize ALL of the train/val JSONL.  New tokenizers reserve
           the chat special tokens ``<|system|>``, ``<|user|>`` and
           ``<|assistant|>`` as well as the forum markers.

The HDF5 layout is the one expected by train-llm-from-scratch:
one flat int32 ``tokens`` dataset; every thread is encoded with our markers as
single special-token ids and followed by ``<|endoftext|>``.  The tokenizer is
saved next to the HDF5 as ``tokenizer.json`` (never inside an HDF5 attribute,
which has a ~64 KB limit at 32k merges).

Examples (run from the tunGPT root):

    python experiments/scratch_gpt/prepare_data.py char --workers 1

    python experiments/scratch_gpt/prepare_data.py bpe --workers 4

If tokenizer training finished but encoding was interrupted, rerun with:

    python experiments/scratch_gpt/prepare_data.py bpe \
        --existing_tokenizer experiments/scratch_gpt/data/bpe32k/tokenizer.json \
        --workers 4
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import random
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (  # noqa: E402
    CHAR_SPECIAL_TOKENS,
    CHAT_SPECIAL_TOKENS,
    EOT,
    H5TokenWriter,
    TUNGPT_ROOT,
    CharTokenizer,
    add_repo_to_path,
    iter_jsonl_texts,
    load_tokenizer_file,
    repo_root_from_arg,
    resolve_cli_path,
    resolve_tungpt_path,
    sample_jsonl_texts,
    write_json,
)

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - tqdm is in the repo requirements
    def tqdm(iterable, **kwargs):  # type: ignore
        return iterable


_WORKER_TOK: Any = None


def _init_worker(tok_path: str, repo_root: str) -> None:
    global _WORKER_TOK
    _WORKER_TOK = load_tokenizer_file(tok_path, repo_root)


def _encode_batch(tok: Any, texts: list[str]) -> tuple[np.ndarray, int, int]:
    eot = tok.eot_token
    ids: list[int] = []
    n_chars = 0
    for text in texts:
        n_chars += len(text)
        ids.extend(tok.encode(text, allowed_special="all"))
        ids.append(eot)
    return np.asarray(ids, dtype=np.int32), n_chars, len(texts)


def _encode_batch_worker(texts: list[str]) -> tuple[np.ndarray, int, int]:
    if _WORKER_TOK is None:
        raise RuntimeError("tokenizer worker was not initialized")
    return _encode_batch(_WORKER_TOK, texts)


def iter_jsonl_batches(path: Path, field: str, batch_docs: int) -> Iterator[list[str]]:
    batch: list[str] = []
    for text in iter_jsonl_texts(path, field):
        batch.append(text)
        if len(batch) >= batch_docs:
            yield batch
            batch = []
    if batch:
        yield batch


def encode_jsonl_to_h5(
    tok: Any,
    tok_path: Path,
    train_jsonl: Path,
    out_h5: Path,
    *,
    field: str,
    workers: int,
    batch_docs: int,
    repo_root: Path,
    seed: int,
    desc: str,
) -> dict[str, Any]:
    """Tokenize a JSONL file into an HDF5 token stream, optionally in parallel."""
    writer = H5TokenWriter(out_h5)
    n_tokens = 0
    n_chars = 0
    n_docs = 0
    batches = iter_jsonl_batches(train_jsonl, field, batch_docs)

    if workers <= 1:
        iterator = (_encode_batch(tok, batch) for batch in batches)
    else:
        pool = multiprocessing.Pool(
            processes=int(workers),
            initializer=_init_worker,
            initargs=(str(tok_path), str(repo_root)),
        )
        iterator = pool.imap(_encode_batch_worker, batches, chunksize=1)

    try:
        for arr, chars, docs in tqdm(iterator, desc=f"  encode {desc}", unit="batch", mininterval=2.0):
            writer.add(arr)
            n_tokens += int(arr.size)
            n_chars += int(chars)
            n_docs += int(docs)
    finally:
        if workers > 1:
            pool.close()
            pool.join()

    attrs = {
        "vocab_size": int(tok.n_vocab),
        "tokenizer_type": str(tok.to_dict().get("type", "unknown")),
        "n_documents": int(n_docs),
        "n_chars": int(n_chars),
        "n_tokens": int(writer.n_tokens),
        "chars_per_token": float(n_chars / max(1, writer.n_tokens)),
        "source": str(train_jsonl),
        "seed": int(seed),
    }
    writer.close(attrs)
    return {
        "docs": n_docs,
        "chars": n_chars,
        "tokens": int(writer.n_tokens),
        "chars_per_token": float(n_chars / max(1, writer.n_tokens)),
    }


def encode_docs_to_h5(
    tok: Any,
    docs: list[str],
    out_h5: Path,
    *,
    source: str,
    batch_docs: int,
    desc: str,
) -> dict[str, Any]:
    writer = H5TokenWriter(out_h5)
    n_chars = 0
    n_docs = 0
    for start in tqdm(range(0, len(docs), batch_docs), desc=f"  encode {desc}", unit="batch", mininterval=1.0):
        batch = docs[start : start + batch_docs]
        arr, chars, nd = _encode_batch(tok, batch)
        writer.add(arr)
        n_chars += int(chars)
        n_docs += int(nd)
    attrs = {
        "vocab_size": int(tok.n_vocab),
        "tokenizer_type": str(tok.to_dict().get("type", "unknown")),
        "n_documents": int(n_docs),
        "n_chars": int(n_chars),
        "n_tokens": int(writer.n_tokens),
        "chars_per_token": float(n_chars / max(1, writer.n_tokens)),
        "source": str(source),
    }
    writer.close(attrs)
    return {
        "docs": n_docs,
        "chars": n_chars,
        "tokens": int(writer.n_tokens),
        "chars_per_token": float(n_chars / max(1, writer.n_tokens)),
    }


def write_meta(out_dir: Path, payload: dict[str, Any]) -> None:
    write_json(out_dir / "prep_meta.json", payload)


def print_summary(meta: dict[str, Any], *, level: str) -> None:
    print("\nDone.")
    print(f"  mode              : {level}")
    print(f"  tokenizer         : {meta['tokenizer_path']}")
    print(f"  vocab size        : {meta['vocab_size']:,}")
    print(f"  train             : {meta['train']['docs']:,} docs, {meta['train']['chars']:,} chars, "
          f"{meta['train']['tokens']:,} tokens ({meta['train']['chars_per_token']:.3f} chars/token)")
    print(f"  val               : {meta['val']['docs']:,} docs, {meta['val']['chars']:,} chars, "
          f"{meta['val']['tokens']:,} tokens ({meta['val']['chars_per_token']:.3f} chars/token)")
    if level == "bpe":
        tok = meta["train"]["tokens"]
        for label, batch, accum, world in (
            ("Option B, 1 GPU (batch 4 x ctx 1024 x accum 8)", 4, 8, 1),
            ("Option B, 2 GPUs (batch 4 x ctx 1024 x accum 8)", 4, 8, 2),
        ):
            per_step = batch * 1024 * accum * world
            steps_epoch = tok // per_step
            print(f"  {label}: {per_step:,} tok/step -> ~{steps_epoch:,} steps/epoch, "
                  f"~{2 * steps_epoch:,} steps for 2 epochs")


def run_char(args: argparse.Namespace, repo_root: Path) -> None:
    train_jsonl = resolve_tungpt_path(args.train_jsonl)
    val_jsonl = resolve_tungpt_path(args.val_jsonl)
    out_dir = resolve_cli_path(args.out_dir)
    assert out_dir is not None
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = out_dir / "tokenizer.json"

    print(f"Sampling ~{args.train_mb:g} MB of train threads from {train_jsonl} ...")
    train_docs = sample_jsonl_texts(train_jsonl, int(args.train_mb * 1e6), seed=args.seed, field=args.field)
    if not train_docs:
        raise SystemExit(f"no valid records found in {train_jsonl}")
    rng = random.Random(args.seed)
    rng.shuffle(train_docs)

    print(f"Sampling ~{args.val_mb:g} MB of val threads from {val_jsonl} ...")
    val_docs = sample_jsonl_texts(val_jsonl, int(args.val_mb * 1e6), seed=args.seed + 1, field=args.field)
    if not val_docs:
        raise SystemExit(f"no valid records found in {val_jsonl}")
    rng.shuffle(val_docs)

    if args.existing_tokenizer:
        tok = load_tokenizer_file(args.existing_tokenizer, repo_root)
        if not isinstance(tok, CharTokenizer):
            raise SystemExit("--existing_tokenizer for the char mode must be a char tokenizer")
        existing = resolve_tungpt_path(args.existing_tokenizer)
        if existing.resolve() != tok_path.resolve():
            tok.save(tok_path)
        print(f"Loaded existing character tokenizer: {tok.n_vocab:,} ids")
    else:
        chars: set[str] = set()
        for doc in train_docs:
            chars.update(doc)
        tok = CharTokenizer(sorted(chars), CHAR_SPECIAL_TOKENS)
        tok.save(tok_path)
        print(f"Built character tokenizer: {len(chars):,} characters + "
              f"{len(tok.special_tokens)} specials = {tok.n_vocab:,} ids")

    print(f"Number of train docs in slice: {len(train_docs):,}; val docs: {len(val_docs):,}")
    train_stats = encode_docs_to_h5(
        tok, train_docs, out_dir / "train.h5",
        source=str(train_jsonl), batch_docs=args.batch_docs, desc="train",
    )
    val_stats = encode_docs_to_h5(
        tok, val_docs, out_dir / "val.h5",
        source=str(val_jsonl), batch_docs=args.batch_docs, desc="val",
    )
    meta = {
        "mode": "char",
        "seed": int(args.seed),
        "train_jsonl": str(train_jsonl),
        "val_jsonl": str(val_jsonl),
        "train_mb_requested": float(args.train_mb),
        "val_mb_requested": float(args.val_mb),
        "tokenizer_path": str(tok_path),
        "vocab_size": int(tok.n_vocab),
        "special_tokens": list(tok.special_tokens.keys()),
        "train": train_stats,
        "val": val_stats,
        "settings": {
            "field": args.field,
            "batch_docs": int(args.batch_docs),
            "train_h5": str(out_dir / "train.h5"),
            "val_h5": str(out_dir / "val.h5"),
        },
    }
    write_meta(out_dir, meta)
    print_summary(meta, level="char")
    print("\nNext: python experiments/scratch_gpt/train.py --config experiments/scratch_gpt/configs/char_toy.json")


def run_bpe(args: argparse.Namespace, repo_root: Path) -> None:
    train_jsonl = resolve_tungpt_path(args.train_jsonl)
    val_jsonl = resolve_tungpt_path(args.val_jsonl)
    out_dir = resolve_cli_path(args.out_dir)
    assert out_dir is not None
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = out_dir / "tokenizer.json"

    add_repo_to_path(repo_root)
    from src.tokenizer.bpe import BPETokenizer

    sample_docs: list[str] = []
    if args.existing_tokenizer:
        tok = load_tokenizer_file(args.existing_tokenizer, repo_root)
        if not isinstance(tok, BPETokenizer):
            raise SystemExit("--existing_tokenizer for the bpe mode must be a BPE tokenizer")
        existing = resolve_tungpt_path(args.existing_tokenizer)
        missing_chat = [t for t in CHAT_SPECIAL_TOKENS if t not in tok.special_tokens]
        if missing_chat:
            print(f"  WARNING: existing tokenizer is missing chat special(s): {', '.join(missing_chat)}; "
                  "chat/SFT training needs a fresh tokenizer trained with CHAT_SPECIAL_TOKENS")
        if existing.resolve() != tok_path.resolve():
            tok.save(tok_path)
        print(f"Loaded existing BPE tokenizer: {tok.n_vocab:,} ids, {len(tok.merges):,} merges")
    else:
        print(f"Sampling ~{args.bpe_train_mb:g} MB of train threads uniformly from {train_jsonl} ...")
        sample_docs = sample_jsonl_texts(
            train_jsonl, int(args.bpe_train_mb * 1e6), seed=args.seed, field=args.field
        )
        if not sample_docs:
            raise SystemExit(f"no valid records found in {train_jsonl}")
        rng = random.Random(args.seed)
        rng.shuffle(sample_docs)
        sample_chars = sum(map(len, sample_docs))
        print(f"  {len(sample_docs):,} threads, {sample_chars:,} chars")
        print(f"Training byte-level BPE to vocab {args.vocab_size:,} "
              f"({args.vocab_size - 256 - len(CHAT_SPECIAL_TOKENS):,} merges, "
              f"chat specials: {', '.join(CHAT_SPECIAL_TOKENS)}) ...")
        t0 = time.perf_counter()
        tok = BPETokenizer.train(
            sample_docs,
            int(args.vocab_size),
            special_tokens=CHAT_SPECIAL_TOKENS,
            verbose=bool(args.verbose),
        )
        print(f"  tokenizer trained in {time.perf_counter() - t0:.1f}s; vocab {tok.n_vocab:,}")
        tok.save(tok_path)
        print(f"  saved tokenizer -> {tok_path}")

    print("Tokenizing the FULL train/val corpus into HDF5 "
          f"(workers={args.workers}, batch_docs={args.batch_docs}) ...")
    train_stats = encode_jsonl_to_h5(
        tok, tok_path, train_jsonl, out_dir / "train.h5",
        field=args.field, workers=args.workers, batch_docs=args.batch_docs,
        repo_root=repo_root, seed=args.seed, desc="full train",
    )
    val_stats = encode_jsonl_to_h5(
        tok, tok_path, val_jsonl, out_dir / "val.h5",
        field=args.field, workers=args.workers, batch_docs=args.batch_docs,
        repo_root=repo_root, seed=args.seed, desc="val",
    )
    meta = {
        "mode": "bpe",
        "seed": int(args.seed),
        "train_jsonl": str(train_jsonl),
        "val_jsonl": str(val_jsonl),
        "bpe_train_mb_requested": float(args.bpe_train_mb),
        "bpe_sample_docs": len(sample_docs),
        "bpe_sample_chars": int(sum(map(len, sample_docs))) if sample_docs else None,
        "tokenizer_path": str(tok_path),
        "vocab_size": int(tok.n_vocab),
        "n_merges": int(len(tok.merges)),
        "special_tokens": list(tok.special_tokens.keys()),
        "train": train_stats,
        "val": val_stats,
        "settings": {
            "field": args.field,
            "workers": int(args.workers),
            "batch_docs": int(args.batch_docs),
            "train_h5": str(out_dir / "train.h5"),
            "val_h5": str(out_dir / "val.h5"),
        },
    }
    write_meta(out_dir, meta)
    print_summary(meta, level="bpe")
    print("\nNext: python experiments/scratch_gpt/train.py --config experiments/scratch_gpt/configs/option_b_64m.json")


def build_parser() -> argparse.ArgumentParser:
    data_dir = TUNGPT_ROOT / "data" / "lm_clean"
    root = SCRIPT_DIR / "data"
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo_root", default=None, help="path to train-llm-from-scratch (default: <tunGPT>/train-llm-from-scratch)")
    sub = p.add_subparsers(dest="mode", required=True)

    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--train_jsonl", default=str(data_dir / "train.jsonl"))
        sp.add_argument("--val_jsonl", default=str(data_dir / "val.jsonl"))
        sp.add_argument("--field", default="text", help="JSONL field holding the thread text")
        sp.add_argument("--seed", type=int, default=1337)
        sp.add_argument("--batch_docs", type=int, default=128, help="documents per encode batch")
        sp.add_argument("--existing_tokenizer", default=None,
                        help="reuse an already-trained tokenizer.json and only (re)encode data")

    pc = sub.add_parser("char", help="build char-level toy dataset from a shuffled slice")
    add_common(pc)
    pc.add_argument("--out_dir", default=str(root / "char_toy"))
    pc.add_argument("--train_mb", type=float, default=10.0, help="shuffled slice of train.jsonl in MB")
    pc.add_argument("--val_mb", type=float, default=1.0, help="shuffled slice of val.jsonl in MB")
    pc.add_argument("--workers", type=int, default=1, help="unused for char list encoding; kept for symmetry")

    pb = sub.add_parser("bpe", help="train 32k BPE and tokenize the full corpus")
    add_common(pb)
    pb.add_argument("--out_dir", default=str(root / "clean_32k"))
    pb.add_argument("--vocab_size", type=int, default=32768)
    pb.add_argument("--bpe_train_mb", type=float, default=100.0,
                    help="shuffled sample of train.jsonl used to learn BPE merges")
    pb.add_argument("--workers", type=int, default=4, help="parallel encoding processes")
    pb.add_argument("--verbose", action="store_true", help="print BPE merge progress")
    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    repo_root = repo_root_from_arg(args.repo_root)
    add_repo_to_path(repo_root)
    if args.mode == "char":
        run_char(args, repo_root)
    elif args.mode == "bpe":
        run_bpe(args, repo_root)
    else:
        parser.error(f"unknown mode {args.mode}")


if __name__ == "__main__":
    main()
