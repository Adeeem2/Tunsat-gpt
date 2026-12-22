"""Shared helpers for the tunGPT from-scratch decoder experiment.

Everything here is deliberately plain Python + numpy/h5py/torch.  The model,
tokenizer and training utilities come from the vendored
``train-llm-from-scratch`` repository (see ``repo_root_from_arg``).
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Iterator

SPECIAL_TOKENS = ("<|endoftext|>", "<|thread|>", "<|post|>", "<|end|>")
# Chat/SFT special tokens.  Old 40M checkpoints keep their embedded 4-special
# tokenizer; new models trained from scratch reserve these ids in the tokenizer.
CHAT_ROLE_TOKENS = ("<|system|>", "<|user|>", "<|assistant|>")
CHAT_SPECIAL_TOKENS = SPECIAL_TOKENS + CHAT_ROLE_TOKENS
CHAR_SPECIAL_TOKENS = CHAT_SPECIAL_TOKENS + ("<|unk|>",)
EOT = "<|endoftext|>"
TURN_END = "<|end|>"

DEFAULT_CHAT_SYSTEM_PROMPT = (
    "أنت مساعد ذكي من تونس، تجاوب بالدارجة التونسية أو بالعربية حسب لغة المستخدم، "
    "بطريقة واضحة ومفيدة."
)
DEFAULT_CHAT_STOP_MARKERS = (
    "<|end|>",
    "<|endoftext|>",
    "<|user|>",
    "<|system|>",
    "<|thread|>",
)

SCRATCH_DIR = Path(__file__).resolve().parent
TUNGPT_ROOT = SCRATCH_DIR.parents[1]


def repo_root_from_arg(value: str | None) -> Path:
    """Resolve the train-llm-from-scratch repo root.

    Precedence: explicit CLI value > ``TRAIN_LLM_REPO`` env var >
    ``<tunGPT>/train-llm-from-scratch``.
    """
    if value:
        root = Path(value).expanduser().resolve()
    elif os.environ.get("TRAIN_LLM_REPO"):
        root = Path(os.environ["TRAIN_LLM_REPO"]).expanduser().resolve()
    else:
        root = (TUNGPT_ROOT / "train-llm-from-scratch").resolve()
    if not (root / "src" / "models").is_dir():
        raise SystemExit(
            f"train-llm-from-scratch repo not found at {root}.\n"
            "Pass --repo-root PATH or set the TRAIN_LLM_REPO environment variable."
        )
    return root


def add_repo_to_path(repo_root: Path) -> None:
    text = str(repo_root)
    if text not in sys.path:
        sys.path.insert(0, text)


def resolve_tungpt_path(value: str | os.PathLike[str]) -> Path:
    """Resolve a path stored in a config file.

    Absolute paths are kept.  Relative paths are tried against the current
    working directory first (handy on Kaggle), then against the tunGPT root
    (handy when a script is launched from anywhere).
    """
    p = Path(value).expanduser()
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    return (TUNGPT_ROOT / p).resolve()


def resolve_cli_path(value: str | os.PathLike[str] | None) -> Path | None:
    if value is None:
        return None
    return resolve_tungpt_path(value)


def write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- tokenizers
class CharTokenizer:
    """A tiny character-level tokenizer with the same interface as ``BPETokenizer``.

    Characters are the vocabulary; the corpus markers are single special-token
    ids (exactly as in the BPE run), and any unseen character maps to
    ``<|unk|>``.  This is only used for the fast char-level sanity model.
    """

    def __init__(
        self,
        chars: list[str],
        special_tokens: tuple[str, ...] | list[str] = CHAR_SPECIAL_TOKENS,
    ) -> None:
        specials = [str(t) for t in special_tokens]
        if EOT not in specials:
            raise ValueError(f"character tokenizer needs {EOT} as a special token")
        if "<|unk|>" not in specials:
            specials.append("<|unk|>")
        # Keep special ids first, then characters, so the id layout is stable.
        self.special_tokens: dict[str, int] = {tok: i for i, tok in enumerate(specials)}
        self._special_by_id = {i: tok for tok, i in self.special_tokens.items()}
        self.chars: list[str] = list(chars)
        base = len(self.special_tokens)
        self._char_to_id: dict[str, int] = {ch: base + i for i, ch in enumerate(self.chars)}
        self._id_to_char: list[str] = list(self.chars)
        self._special_split = re.compile(
            "(" + "|".join(re.escape(t) for t in sorted(self.special_tokens, key=len, reverse=True)) + ")"
        )

    @property
    def n_vocab(self) -> int:
        return len(self.special_tokens) + len(self.chars)

    @property
    def eot_token(self) -> int:
        return self.special_tokens[EOT]

    @property
    def unk_token(self) -> int:
        return self.special_tokens["<|unk|>"]

    def encode_ordinary(self, text: str) -> list[int]:
        get = self._char_to_id.get
        unk = self.unk_token
        return [get(ch, unk) for ch in text]

    def encode(self, text: str, allowed_special: str | set[str] = "all") -> list[int]:
        allowed = set(self.special_tokens) if allowed_special == "all" else set(allowed_special)
        if not allowed:
            return self.encode_ordinary(text)
        out: list[int] = []
        for part in self._special_split.split(text):
            if not part:
                continue
            if part in allowed:
                out.append(self.special_tokens[part])
            else:
                out.extend(self.encode_ordinary(part))
        return out

    def decode(self, ids) -> str:
        parts: list[str] = []
        base = len(self.special_tokens)
        for raw in ids:
            i = int(raw)
            if i in self._special_by_id:
                parts.append(self._special_by_id[i])
            elif base <= i < base + len(self._id_to_char):
                parts.append(self._id_to_char[i - base])
            # ids beyond the vocabulary (padding rows of the embedding table) are skipped
        return "".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "char",
            "version": 1,
            "chars": list(self.chars),
            "special_tokens": list(self.special_tokens.keys()),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CharTokenizer":
        if data.get("type") != "char":
            raise ValueError("not a character tokenizer description")
        return cls(
            [str(ch) for ch in data.get("chars", [])],
            [str(t) for t in data.get("special_tokens", CHAR_SPECIAL_TOKENS)],
        )

    def save(self, path: str | os.PathLike[str]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "CharTokenizer":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def tokenizer_from_dict(spec: dict[str, Any], repo_root: str | Path | None = None) -> Any:
    """Build either a ``CharTokenizer`` or the repo's ``BPETokenizer`` from a spec dict."""
    kind = spec.get("type")
    if kind == "char":
        return CharTokenizer.from_dict(spec)
    if kind == "bpe":
        if repo_root is not None:
            add_repo_to_path(Path(repo_root))
        from src.tokenizer.bpe import BPETokenizer

        return BPETokenizer.from_dict(spec)
    raise ValueError(f"unknown tokenizer type: {kind!r}")


def load_tokenizer_file(path: str | os.PathLike[str], repo_root: str | Path | None = None) -> Any:
    p = resolve_tungpt_path(path)
    if not p.exists():
        raise FileNotFoundError(f"tokenizer file not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    return tokenizer_from_dict(data, repo_root)


# --------------------------------------------------------------------------- JSONL corpus
def iter_jsonl_texts(path: str | Path, field: str = "text") -> Iterator[str]:
    """Yield the non-empty ``field`` string from every valid JSONL record."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                doc = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(doc, dict):
                continue
            text = doc.get(field)
            if isinstance(text, str) and text:
                yield text


def count_jsonl(path: str | Path, field: str = "text") -> tuple[int, int]:
    """Return ``(n_records, total_text_chars)`` for a JSONL corpus."""
    n = 0
    chars = 0
    for text in iter_jsonl_texts(path, field):
        n += 1
        chars += len(text)
    return n, chars


def sample_jsonl_texts(
    path: str | Path,
    target_chars: int,
    *,
    seed: int = 1337,
    field: str = "text",
) -> list[str]:
    """Uniformly sample whole records across the whole file until ``target_chars``.

    Two passes: pass 1 counts valid records and their total characters; pass 2
    keeps a random subset of record indices.  Sampling is across the entire
    file, not the head, so every forum has a chance to contribute.
    """
    path = Path(path)
    n_valid, total_chars = count_jsonl(path, field)
    if n_valid == 0 or total_chars == 0:
        return []
    if target_chars >= total_chars:
        return list(iter_jsonl_texts(path, field))

    fraction = target_chars / total_chars
    n_keep = max(1, min(n_valid, int(round(n_valid * fraction))))
    rng = random.Random(seed)
    chosen = set(rng.sample(range(n_valid), n_keep))

    out: list[str] = []
    for index, text in enumerate(iter_jsonl_texts(path, field)):
        if index in chosen:
            out.append(text)
    return out


# --------------------------------------------------------------------------- HDF5 writer
class H5TokenWriter:
    """Write a flat int32 token stream to an HDF5 ``tokens`` dataset in chunks.

    Matches the layout expected by ``data_loader/data_loader.py`` in
    train-llm-from-scratch.  Only small metadata is stored as attributes; the
    tokenizer itself lives in a separate ``tokenizer.json`` file (a 32k-merge
    spec is far too large for an HDF5 attribute).

    ``add`` accepts lists or numpy arrays and buffers them as arrays, so
    tokenizing hundreds of millions of tokens does not spend time converting
    every int in Python.
    """

    def __init__(self, path: str | Path, *, flush_tokens: int = 2_000_000) -> None:
        import h5py

        self._h5py = h5py
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = h5py.File(str(self.path), "w")
        self._flush_tokens = max(1, int(flush_tokens))
        self._ds = self._fh.create_dataset(
            "tokens",
            shape=(0,),
            maxshape=(None,),
            dtype="i4",
            chunks=(min(1_000_000, self._flush_tokens),),
        )
        self._buf: list[Any] = []
        self._buf_len = 0
        self.n_tokens = 0

    def add(self, ids) -> None:
        import numpy as np

        arr = np.asarray(ids, dtype=np.int32)
        if arr.ndim != 1:
            arr = arr.reshape(-1)
        if arr.size == 0:
            return
        self._buf.append(arr)
        self._buf_len += int(arr.size)
        if self._buf_len >= self._flush_tokens:
            self.flush()

    def flush(self) -> None:
        if not self._buf:
            return
        import numpy as np

        arr = self._buf[0] if len(self._buf) == 1 else np.concatenate(self._buf)
        n = int(arr.size)
        self._ds.resize(self.n_tokens + n, axis=0)
        self._ds[self.n_tokens : self.n_tokens + n] = arr
        self.n_tokens += n
        self._buf.clear()
        self._buf_len = 0

    def close(self, attrs: dict[str, Any] | None = None) -> None:
        self.flush()
        if attrs:
            for key, value in attrs.items():
                self._ds.attrs[key] = value
        self._fh.close()


# --------------------------------------------------------------------------- chat template
def encode_ordinary_ids(tokenizer, text: str) -> list[int]:
    """Encode plain message text without treating marker strings as special tokens."""
    if hasattr(tokenizer, "encode_ordinary"):
        return [int(t) for t in tokenizer.encode_ordinary(text)]
    try:
        return [int(t) for t in tokenizer.encode(text, allowed_special=set())]
    except TypeError:
        return [int(t) for t in tokenizer.encode(text)]


def encode_special_ids(tokenizer, marker: str) -> list[int]:
    """Encode a special token string as a single token when the tokenizer knows it."""
    ids = [int(t) for t in tokenizer.encode(marker, allowed_special="all")]
    if len(ids) != 1 or tokenizer.decode(ids) != marker:
        raise ValueError(
            f"tokenizer does not support {marker!r} as a single special token; "
            "train the fresh tokenizer with CHAT_SPECIAL_TOKENS"
        )
    return ids


def render_chat(messages, add_generation_prompt: bool = False) -> str:
    """Render chat messages as plain text (debug/display; training uses encode_chat).

    Template::

        <|system|>{content}<|end|>
        <|user|>{content}<|end|>
        <|assistant|>{content}<|end|>
    """
    parts: list[str] = []
    for message in messages:
        role = str(message.get("role", "")).strip().lower()
        if role not in {"system", "user", "assistant"}:
            raise ValueError(f"unknown chat role: {role!r}")
        parts.append(f"<|{role}|>{message.get('content', '')}{TURN_END}")
    if add_generation_prompt:
        parts.append("<|assistant|>")
    return "".join(parts)


def build_chat_messages(
    question: str,
    *,
    system: str | None = DEFAULT_CHAT_SYSTEM_PROMPT,
    history: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Build a chat prompt: optional system message, optional history, then user question."""
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": str(system).strip()})
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": str(question).strip()})
    return messages


def encode_chat(
    tokenizer,
    messages,
    add_generation_prompt: bool = False,
) -> tuple[list[int], list[int]]:
    """Tokenize a conversation and return aligned ``(ids, loss_mask)``.

    Mask is 1 only on assistant content tokens and the ``<|end|>`` that closes an
    assistant turn.  Role headers, system/user content and user/system turn ends
    are masked out (0), so SFT teaches the model to answer and then stop.
    """
    ids: list[int] = []
    mask: list[int] = []
    for message in messages:
        role = str(message.get("role", "")).strip().lower()
        if role not in {"system", "user", "assistant"}:
            raise ValueError(f"unknown chat role: {role!r}")
        header_ids = encode_special_ids(tokenizer, f"<|{role}|>")
        ids.extend(header_ids)
        mask.extend([0] * len(header_ids))

        content_ids = encode_ordinary_ids(tokenizer, str(message.get("content", "")))
        is_completion = role == "assistant"
        ids.extend(content_ids)
        mask.extend([1 if is_completion else 0] * len(content_ids))

        end_ids = encode_special_ids(tokenizer, TURN_END)
        ids.extend(end_ids)
        mask.extend([1 if is_completion else 0] * len(end_ids))

    if add_generation_prompt:
        header_ids = encode_special_ids(tokenizer, "<|assistant|>")
        ids.extend(header_ids)
        mask.extend([0] * len(header_ids))
    return ids, mask


def encode_chat_prompt(tokenizer, messages) -> list[int]:
    """Token ids for a conversation ending with the ``<|assistant|>`` header."""
    ids, _ = encode_chat(tokenizer, messages, add_generation_prompt=True)
    return ids


# --------------------------------------------------------------------------- generation
DEFAULT_STOP_MARKERS = (
    "<|end|>",
    "<|endoftext|>",
    "<|thread|>",
    "<|user|>",
    "<|system|>",
)


def _special_token_id(tokenizer, marker: str) -> int | None:
    """Best-effort lookup of a special marker's id in either tokenizer class."""
    specials = getattr(tokenizer, "special_tokens", None)
    if isinstance(specials, dict) and marker in specials:
        return int(specials[marker])
    try:
        encoded = tokenizer.encode(marker, allowed_special="all")
    except Exception:
        return None
    return int(encoded[0]) if len(encoded) == 1 else None


def _detect_repeated_suffix(
    ids: list[int], *, max_period: int = 64, min_repeats: int = 4
) -> tuple[int, int] | None:
    """Return ``(period, repeats)`` if the tail is one block repeated consecutively.

    For example tokens ``A B A B A B A B`` return ``(2, 4)``.  A period of one
    token needs at least ``max(min_repeats, 8)`` repetitions so normal doubled
    laughter/punctuation is not treated as a loop.
    """
    n = len(ids)
    if n < 2:
        return None
    limit = min(max_period, n // max(1, min_repeats))
    for period in range(1, limit + 1):
        needed = min_repeats if period > 1 else max(min_repeats, 8)
        if n < period * needed:
            continue
        block = ids[n - period :]
        repeats = 1
        while (
            (repeats + 1) * period <= n
            and ids[n - (repeats + 1) * period : n - repeats * period] == block
        ):
            repeats += 1
        if repeats >= needed:
            return period, repeats
    return None


def generate_continuation(
    model,
    tokenizer,
    prompt: str = "",
    *,
    prompt_ids: list[int] | None = None,
    max_new_tokens: int = 80,
    temperature: float = 0.8,
    top_k: int | None = 50,
    top_p: float | None = 0.95,
    min_p: float | None = None,
    repetition_penalty: float = 1.15,
    frequency_penalty: float = 0.15,
    presence_penalty: float = 0.0,
    no_repeat_ngram_size: int | None = 3,
    loop_guard: bool = True,
    loop_guard_repeats: int = 4,
    loop_guard_max_period: int = 64,
    stop_markers: tuple[str, ...] | list[str] | None = DEFAULT_STOP_MARKERS,
    include_prompt_in_penalties: bool = False,
    generator=None,
    return_stop_reason: bool = False,
) -> str | tuple[str, str | None]:
    """Encode ``prompt`` (special markers allowed) and decode only the new tokens.

    Pass pre-encoded ``prompt_ids`` instead of ``prompt`` when the caller already
    built the exact token sequence (for example the masked chat template).

    Anti-repetition decoding (all optional, on by default):

    - ``repetition_penalty``: divide logits of already-seen tokens by this factor
      (multiply if negative) - the classic Keskar et al. penalty.
    - ``frequency_penalty`` / ``presence_penalty``: subtract a per-occurrence or
      one-off penalty for seen tokens (OpenAI-style).
    - ``no_repeat_ngram_size``: ban any token that would complete an n-gram that
      already occurred in the sequence (prompt + generated).
    - ``loop_guard``: stop and trim the tail if the generated tokens fall into a
      repeating block (e.g. ``ليبيا و ليبيا و ليبيا ...``).
    - ``stop_markers``: stop generation when one of these special tokens is sampled
      (the marker itself is not included in the returned text).

    Seen-token counts are over the generated tokens only unless
    ``include_prompt_in_penalties=True``.

    When ``return_stop_reason=True`` the return value is ``(text, marker)`` where
    ``marker`` is the stop marker that ended generation (or ``None`` when the token
    budget / loop guard stopped it).  This lets a caller build a multi-round thread
    and know when the model emitted ``<|end|>``.
    """
    import torch

    from src.inference.sampling import sample_next_token

    ids = list(prompt_ids) if prompt_ids is not None else tokenizer.encode(prompt, allowed_special="all")
    if not ids:
        return ("", None) if return_stop_reason else ""
    device = next(model.parameters()).device
    context = torch.tensor([ids], dtype=torch.long, device=device)

    stop_ids: set[int] = set()
    stop_marker_by_id: dict[int, str] = {}
    for marker in stop_markers or ():
        tid = _special_token_id(tokenizer, marker)
        if tid is not None:
            stop_ids.add(tid)
            stop_marker_by_id[tid] = marker
    stop_reason: str | None = None

    seen_counts: dict[int, int] = {int(t): 1 for t in ids} if include_prompt_in_penalties else {}
    generated: list[int] = []

    window = int(getattr(model, "context_length", 0) or 0)
    if window <= 0:
        window = context.size(1) + max_new_tokens
    window = max(1, min(window, int(getattr(model, "context_length", window))))

    was_training = model.training
    model.eval()
    all_ids = context
    has_cache_api = hasattr(model, "new_cache") and hasattr(model, "forward_hidden")
    with torch.no_grad():
        if has_cache_api:
            cache = model.new_cache(1)
            hidden = model.forward_hidden(context[:, -window:], cache)
        else:
            cache = None
            hidden = None

        for _ in range(max_new_tokens):
            if has_cache_api:
                logits = model.lm_head(hidden[:, -1, :])
            else:
                out = model(all_ids[:, -window:])
                logits = (out[0] if isinstance(out, tuple) else out)[:, -1, :]
            logits = logits.float().clone()

            if seen_counts:
                seen_toks = torch.tensor(list(seen_counts.keys()), dtype=torch.long, device=logits.device)
                seen_vals = logits[0, seen_toks]
                if repetition_penalty and repetition_penalty != 1.0:
                    seen_vals = torch.where(
                        seen_vals < 0, seen_vals * repetition_penalty, seen_vals / repetition_penalty
                    )
                    logits[0, seen_toks] = seen_vals
                if frequency_penalty:
                    seen_freq = torch.tensor(
                        list(seen_counts.values()), dtype=logits.dtype, device=logits.device
                    )
                    logits[0, seen_toks] -= frequency_penalty * seen_freq
                if presence_penalty:
                    logits[0, seen_toks] -= presence_penalty

            n = int(no_repeat_ngram_size or 0)
            if n > 1:
                full = list(ids) + generated
                if len(full) >= n:
                    prefix = tuple(full[-(n - 1) :])
                    banned: set[int] = set()
                    for i in range(len(full) - n + 1):
                        if tuple(full[i : i + n - 1]) == prefix:
                            banned.add(full[i + n - 1])
                    if banned and len(banned) < logits.size(-1):
                        ban_toks = torch.tensor(list(banned), dtype=torch.long, device=logits.device)
                        logits[0, ban_toks] = float("-inf")

            next_token = sample_next_token(
                logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
                generator=generator,
            )
            tok = int(next_token.item())
            if tok in stop_ids:
                stop_reason = stop_marker_by_id.get(tok)
                break

            generated.append(tok)
            if include_prompt_in_penalties or repetition_penalty or frequency_penalty or presence_penalty:
                seen_counts[tok] = seen_counts.get(tok, 0) + 1

            if loop_guard:
                hit = _detect_repeated_suffix(
                    generated, max_period=loop_guard_max_period, min_repeats=loop_guard_repeats
                )
                if hit is not None:
                    period, repeats = hit
                    del generated[-(repeats - 1) * period :]
                    break

            all_ids = torch.cat([all_ids, next_token], dim=1)
            if has_cache_api:
                if cache.length >= window:  # out of room: keep the latest half and continue
                    cache.reset()
                    hidden = model.forward_hidden(all_ids[:, -(window // 2) :], cache)
                else:
                    hidden = model.forward_hidden(next_token, cache)

    if was_training:
        model.train()
    text = tokenizer.decode(generated)
    return (text, stop_reason) if return_stop_reason else text


def generate_chat(
    model,
    tokenizer,
    question: str,
    *,
    system: str | None = DEFAULT_CHAT_SYSTEM_PROMPT,
    history: list[dict[str, str]] | None = None,
    max_new_tokens: int = 256,
    temperature: float = 0.6,
    top_k: int | None = 50,
    top_p: float | None = 0.95,
    min_p: float | None = None,
    repetition_penalty: float = 1.15,
    frequency_penalty: float = 0.15,
    presence_penalty: float = 0.0,
    no_repeat_ngram_size: int | None = 3,
    loop_guard: bool = True,
    loop_guard_repeats: int = 4,
    generator=None,
    return_stop_reason: bool = False,
) -> str | tuple[str, str | None]:
    """Generate one assistant reply using the ``<|system|>/<|user|>/<|assistant|>`` template."""
    messages = build_chat_messages(question, system=system, history=history)
    prompt_ids = encode_chat_prompt(tokenizer, messages)
    stop_markers = list(DEFAULT_CHAT_STOP_MARKERS)
    result = generate_continuation(
        model,
        tokenizer,
        prompt_ids=prompt_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        repetition_penalty=repetition_penalty,
        frequency_penalty=frequency_penalty,
        presence_penalty=presence_penalty,
        no_repeat_ngram_size=no_repeat_ngram_size,
        loop_guard=loop_guard,
        loop_guard_repeats=loop_guard_repeats,
        stop_markers=stop_markers,
        generator=generator,
        return_stop_reason=return_stop_reason,
    )
    if return_stop_reason:
        text, stop_reason = result
        return text.strip(), stop_reason
    return result.strip()


def load_prompts(path: str | Path) -> list[str]:
    path = Path(path)
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return [str(item) for item in data]
    return []
