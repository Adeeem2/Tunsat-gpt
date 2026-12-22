"""Generate continuations from a tunGPT from-scratch checkpoint.

The checkpoint written by ``train.py`` embeds both the model config and the
tokenizer spec (char or BPE), so only the checkpoint path is required:

    python experiments/scratch_gpt/generate.py \
        --checkpoint experiments/scratch_gpt/runs/char_toy/final_model.pt \
        --prompt-file experiments/scratch_gpt/prompts/char_toy_prompts.json \
        --max-new-tokens 120

    python experiments/scratch_gpt/generate.py \
        --checkpoint experiments/scratch_gpt/runs/option_b_40m/final_model.pt \
        --prompt-file experiments/scratch_gpt/prompts/option_b_prompts.json \
        --max-new-tokens 120 --temperature 0.8 --top-k 50 --top-p 0.95

Anti-repetition decoding is on by default: repetition penalty 1.15, frequency
penalty 0.15, no-repeat 3-grams, a loop guard and stop markers
(``<|end|>``, ``<|endoftext|>``, ``<|thread|>``).  Override with
``--repetition-penalty``, ``--frequency-penalty``, ``--presence-penalty``,
``--no-repeat-ngram-size``, ``--no-loop-guard`` or ``--include-prompt-in-penalties``.

You can also pass ``--prompt "<|thread|> forum=... title=...\n<|post|>"``
(repeatable) or override the tokenizer with ``--tokenizer path/to/tokenizer.json``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (  # noqa: E402
    add_repo_to_path,
    generate_continuation,
    load_prompts,
    load_tokenizer_file,
    repo_root_from_arg,
    resolve_tungpt_path,
    tokenizer_from_dict,
)

DEFAULT_PROMPT = "<|thread|> forum=المنتدى العام title=شنوة رايكم\n<|post|>"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="model checkpoint (last.pt, final_model.pt, or a snapshot)")
    parser.add_argument("--prompt", action="append", default=None, help="prompt text (repeatable; markers allowed)")
    parser.add_argument("--prompt-file", default=None, help="JSON list of prompt strings")
    parser.add_argument("--tokenizer", default=None, help="optional tokenizer.json override")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50, help="0 disables top-k")
    parser.add_argument("--top-p", type=float, default=0.95, help="nucleus sampling, e.g. 0.95 (0 disables)")
    parser.add_argument("--min-p", type=float, default=None, help="min-p sampling, e.g. 0.05")
    parser.add_argument("--repetition-penalty", type=float, default=1.15,
                        help="Keskar-style penalty on already-generated tokens (1.0 disables)")
    parser.add_argument("--frequency-penalty", type=float, default=0.15,
                        help="subtract freq_penalty * count for each generated token (0 disables)")
    parser.add_argument("--presence-penalty", type=float, default=0.0,
                        help="subtract a one-off penalty for tokens already generated (0 disables)")
    parser.add_argument("--no-repeat-ngram-size", type=int, default=3,
                        help="ban repeating an n-gram of this size (0 disables)")
    parser.add_argument("--no-loop-guard", dest="loop_guard", action="store_false",
                        help="disable the repeated-block loop guard")
    parser.add_argument("--loop-guard-repeats", type=int, default=4,
                        help="stop when the same token block repeats this many times in a row")
    parser.add_argument("--include-prompt-in-penalties", action="store_true",
                        help="also count prompt tokens for repetition/frequency/presence penalties")
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--repo_root", default=None, help="path to train-llm-from-scratch")
    args = parser.parse_args()

    if args.seed is not None:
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

    if args.tokenizer:
        tok = load_tokenizer_file(args.tokenizer, repo_root)
    elif isinstance(cfg.get("tokenizer"), dict):
        tok = tokenizer_from_dict(cfg["tokenizer"], repo_root)
    elif cfg.get("tokenizer_path"):
        tok = load_tokenizer_file(cfg["tokenizer_path"], repo_root)
    else:
        raise SystemExit("checkpoint has no tokenizer spec; pass --tokenizer path/to/tokenizer.json")

    prompts: list[str] = []
    if args.prompt_file:
        p = resolve_tungpt_path(args.prompt_file)
        if not p.exists():
            raise SystemExit(f"prompt file not found: {p}")
        prompts.extend(load_prompts(p))
    if args.prompt:
        prompts.extend(args.prompt)
    if not prompts:
        prompts = [DEFAULT_PROMPT]

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded {ckpt_path}")
    print(f"  arch={cfg.get('arch', 'classic')} | params={n_params:,} (~{n_params / 1e6:.2f}M) | "
          f"vocab={cfg.get('vocab_size')} | ctx={getattr(model, 'context_length', None)} | device={device}")
    print(f"  tokenizer={type(tok).__name__} | {len(prompts)} prompt(s) x {args.num_samples} sample(s)")

    top_k = args.top_k if args.top_k and args.top_k > 0 else None
    top_p = args.top_p if args.top_p is not None and 0.0 < args.top_p < 1.0 else None
    min_p = args.min_p if args.min_p is not None and 0.0 < args.min_p < 1.0 else None
    no_repeat_ngram_size = args.no_repeat_ngram_size if args.no_repeat_ngram_size and args.no_repeat_ngram_size > 1 else None
    print(f"  decoding: temp={args.temperature} top_k={top_k} top_p={top_p} min_p={min_p} | "
          f"rep_pen={args.repetition_penalty} freq_pen={args.frequency_penalty} "
          f"pres_pen={args.presence_penalty} no_repeat_ngram={no_repeat_ngram_size} "
          f"loop_guard={args.loop_guard}(x{args.loop_guard_repeats})")

    for pi, prompt in enumerate(prompts):
        for si in range(max(1, args.num_samples)):
            cont = generate_continuation(
                model, tok, prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
                repetition_penalty=args.repetition_penalty,
                frequency_penalty=args.frequency_penalty,
                presence_penalty=args.presence_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                loop_guard=args.loop_guard,
                loop_guard_repeats=args.loop_guard_repeats,
                include_prompt_in_penalties=args.include_prompt_in_penalties,
            )
            print(f"\n=== prompt {pi + 1} / sample {si + 1} ===")
            print(prompt + cont)


if __name__ == "__main__":
    main()
