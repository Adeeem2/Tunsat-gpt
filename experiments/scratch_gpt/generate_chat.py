"""Chat-style generation from a tunGPT SFT checkpoint.

The SFT checkpoint embeds the tokenizer spec and chat config, so only the
checkpoint path and a question are needed::

    python experiments/scratch_gpt/generate_chat.py \
        --checkpoint experiments/scratch_gpt/runs/option_b_64m_sft/final_model.pt \
        --question "شنوة أحسن طريقة باش نحافظ على بطارية الهاتف؟"

Multiple questions can be passed with ``--question`` (repeatable) or
``--prompt-file`` (JSON list of question strings / chat records).  The model is
prompted with the same ``<|system|>/<|user|>/<|assistant|>`` template used in
SFT and stops at ``<|end|>``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (  # noqa: E402
    DEFAULT_CHAT_SYSTEM_PROMPT,
    add_repo_to_path,
    generate_chat,
    load_prompts,
    load_tokenizer_file,
    repo_root_from_arg,
    resolve_tungpt_path,
    tokenizer_from_dict,
)


def load_questions(prompt_file: str | Path | None) -> list[str]:
    if not prompt_file:
        return []
    path = resolve_tungpt_path(prompt_file)
    if not path.exists():
        raise SystemExit(f"prompt file not found: {path}")
    questions = load_prompts(path)
    if questions:
        return questions
    # Also accept JSONL chat records ({"messages": ...} / {"prompt": ...})
    out: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            doc = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(doc, dict):
            continue
        if isinstance(doc.get("prompt"), str):
            out.append(doc["prompt"])
        elif isinstance(doc.get("question"), str):
            out.append(doc["question"])
        elif isinstance(doc.get("messages"), list):
            for msg in reversed(doc["messages"]):
                if isinstance(msg, dict) and msg.get("role") == "user":
                    out.append(str(msg.get("content", "")))
                    break
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="SFT checkpoint (final_model.pt / last.pt / snapshot)")
    parser.add_argument("--question", action="append", default=None, help="user question (repeatable)")
    parser.add_argument("--prompt-file", default=None, help="JSON list of questions or chat JSONL")
    parser.add_argument("--system", default=DEFAULT_CHAT_SYSTEM_PROMPT, help="system prompt")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-k", type=int, default=50, help="0 disables")
    parser.add_argument("--top-p", type=float, default=0.95, help="0 disables")
    parser.add_argument("--min-p", type=float, default=None)
    parser.add_argument("--repetition-penalty", type=float, default=1.15)
    parser.add_argument("--frequency-penalty", type=float, default=0.15)
    parser.add_argument("--presence-penalty", type=float, default=0.0)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=3)
    parser.add_argument("--no-loop-guard", dest="loop_guard", action="store_false")
    parser.add_argument("--loop-guard-repeats", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repo_root", default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    repo_root = repo_root_from_arg(args.repo_root)
    add_repo_to_path(repo_root)

    from src.checkpoint import load_checkpoint, load_model_weights, model_state_from_checkpoint
    from src.device import resolve_device
    from src.models.factory import build_model

    ckpt_path = resolve_tungpt_path(args.checkpoint)
    if not ckpt_path.exists():
        raise SystemExit(f"checkpoint not found: {ckpt_path}")
    ck = load_checkpoint(str(ckpt_path), map_location="cpu")
    cfg = dict(ck.get("cfg") or ck.get("config") or {})
    if not cfg:
        raise SystemExit(f"checkpoint has no model config: {ckpt_path}")

    model = build_model(cfg)
    load_model_weights(model, model_state_from_checkpoint(ck), source=str(ckpt_path))
    device = resolve_device(args.device)
    model = model.to(device).eval()

    if isinstance(cfg.get("tokenizer"), dict):
        tok = tokenizer_from_dict(cfg["tokenizer"], repo_root)
    elif cfg.get("tokenizer_path"):
        tok = load_tokenizer_file(cfg["tokenizer_path"], repo_root)
    else:
        raise SystemExit("checkpoint has no embedded tokenizer spec")

    questions: list[str] = []
    if args.prompt_file:
        questions.extend(load_questions(args.prompt_file))
    if args.question:
        questions.extend(args.question)
    if not questions:
        questions = ["سلام، شنوة أحوالك؟"]

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded {ckpt_path}")
    print(f"  params={n_params:,} (~{n_params / 1e6:.2f}M) | ctx={getattr(model, 'context_length', None)} | "
          f"device={device} | step={ck.get('step')} | stage={ck.get('stage')}")

    top_k = args.top_k if args.top_k and args.top_k > 0 else None
    top_p = args.top_p if args.top_p is not None and 0.0 < args.top_p < 1.0 else None
    min_p = args.min_p if args.min_p is not None and 0.0 < args.min_p < 1.0 else None
    no_repeat = args.no_repeat_ngram_size if args.no_repeat_ngram_size and args.no_repeat_ngram_size > 1 else None

    for i, question in enumerate(questions, 1):
        answer = generate_chat(
            model, tok, question,
            system=args.system or None,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            repetition_penalty=args.repetition_penalty,
            frequency_penalty=args.frequency_penalty,
            presence_penalty=args.presence_penalty,
            no_repeat_ngram_size=no_repeat,
            loop_guard=args.loop_guard,
            loop_guard_repeats=args.loop_guard_repeats,
            return_stop_reason=True,
        )
        text, stop_reason = answer
        print(f"\n=== question {i} ===")
        print(f"User: {question}")
        print(f"Assistant: {text if text else '(empty reply)'}")
        if stop_reason:
            print(f"[stop reason: {stop_reason}]")


if __name__ == "__main__":
    main()
