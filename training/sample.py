#!/usr/bin/env python3
"""Sample Tunisian forum replies from a trained tunGPT adapter.

The model is prompted with the same markers used during continued pretraining::

    <|thread|> forum=... title=...
    <|post|> first post
    <|post|> second post
    <|post|>

and generation stops at ``<|end|>`` (or EOS).

Examples
--------
    # single reply, base model + LoRA adapter
    python training/sample.py --model Qwen/Qwen3-4B-Base \
        --adapter out/qwen-tungpt-lora \
        --forum "المنتدى العام" --title "شنوة رايكم" \
        --post "..." --num-samples 3

    # merged model, greedy decoding
    python training/sample.py --model out/qwen-tungpt-lora-merged \
        --post "..." --greedy

    # interactive REPL: type posts, /gen to reply, /reset, /quit
    python training/sample.py --model ... --adapter ... --interactive
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

log = logging.getLogger("sample")

SPECIAL_TOKENS = ["<|thread|>", "<|post|>", "<|end|>"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample from a tunGPT Qwen model")
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-4B-Base",
        help="Base checkpoint or a merged model directory",
    )
    parser.add_argument(
        "--adapter",
        default=None,
        help="LoRA adapter directory (omit when --model is already merged)",
    )
    parser.add_argument("--forum", default="forum")
    parser.add_argument("--title", default="")
    parser.add_argument(
        "--post",
        action="append",
        default=[],
        help="Thread context post; repeat for several (oldest first)",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Single post shorthand appended to --post",
    )
    parser.add_argument(
        "--prompt-file",
        default=None,
        help="Read the complete prompt verbatim from this file instead",
    )
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--greedy",
        action="store_true",
        help="Disable sampling (temperature/top-p are ignored)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print one JSON object per sample instead of plain text",
    )
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--load-in-4bit", action="store_true", help="Load base in NF4")
    parser.add_argument(
        "--attn-implementation",
        default="sdpa",
        choices=["sdpa", "eager", "flash_attention_2"],
        help="Use 'eager' if SDPA crashes with an illegal memory access on a T4",
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "fp16", "bf16", "fp32"],
        help="'auto' picks bf16 only on native Ampere+ (capability >= 8), else fp16",
    )
    parser.add_argument(
        "--special-markers",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="The adapter was trained with the markers as added special tokens",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def build_prompt(args: argparse.Namespace) -> str:
    if args.prompt_file:
        return Path(args.prompt_file).read_text(encoding="utf-8")

    posts = list(args.post or [])
    if args.prompt:
        posts.append(args.prompt)

    header = f"<|thread|> forum={args.forum}"
    if args.title:
        header += f" title={args.title}"
    lines = [header]
    lines.extend(f"<|post|> {post}" for post in posts)
    lines.append("<|post|>")
    return "\n".join(lines)


def load_model_and_tokenizer(args: argparse.Namespace):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer_dir = args.adapter or args.model
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_dir, trust_remote_code=args.trust_remote_code
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if args.special_markers:
        tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})

    if args.dtype == "fp16":
        dtype = torch.float16
    elif args.dtype == "bf16":
        dtype = torch.bfloat16
    elif args.dtype == "fp32":
        dtype = torch.float32
    elif torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        dtype = torch.bfloat16  # native bf16 only on Ampere+; T4 emulates it
    elif torch.cuda.is_available():
        dtype = torch.float16
    else:
        dtype = torch.float32
    kwargs = dict(
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=args.trust_remote_code,
        attn_implementation=args.attn_implementation,
    )
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        kwargs.pop("torch_dtype", None)

    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    if args.special_markers:
        model.resize_token_embeddings(len(tokenizer))
    model.eval()

    if args.adapter:
        from peft import PeftModel

        log.info("Loading adapter %s", args.adapter)
        model = PeftModel.from_pretrained(model, args.adapter).eval()

    return model, tokenizer


def make_stopping_criteria(
    marker_ids: list[int],
    tokenizer=None,
    stop_text: str | None = None,
    prompt_len: int = 0,
):
    from transformers import StoppingCriteria, StoppingCriteriaList

    class StopOnMarkers(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs) -> bool:  # noqa: ANN001
            return all(int(row[-1]) in marker_ids for row in input_ids)

    class StopOnText(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs) -> bool:  # noqa: ANN001
            generated = input_ids[:, prompt_len:]
            texts = tokenizer.batch_decode(generated, skip_special_tokens=False)
            return all(stop_text in text for text in texts)

    criteria = []
    if marker_ids:
        criteria.append(StopOnMarkers())
    if stop_text and tokenizer is not None:
        criteria.append(StopOnText())
    return StoppingCriteriaList(criteria)


def generate(args: argparse.Namespace, model, tokenizer, prompt: str) -> list[str]:
    import torch

    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = encoded["input_ids"].to(model.device)
    attention_mask = encoded["attention_mask"].to(model.device)

    prompt_len = input_ids.shape[-1]
    marker_ids: list[int] = []
    if args.special_markers:
        end_id = tokenizer.convert_tokens_to_ids("<|end|>")
        if isinstance(end_id, int) and end_id != tokenizer.unk_token_id:
            marker_ids.append(end_id)
    eos_ids = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
    stop_ids = sorted({int(i) for i in marker_ids + eos_ids if i is not None})

    if args.seed is not None:
        torch.manual_seed(args.seed)

    generation_kwargs = dict(
        max_new_tokens=args.max_new_tokens,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        eos_token_id=stop_ids or tokenizer.eos_token_id,
        stopping_criteria=make_stopping_criteria(
            marker_ids,
            tokenizer=tokenizer,
            stop_text=None if args.special_markers else "<|end|>",
            prompt_len=prompt_len,
        ),
    )
    if args.greedy:
        generation_kwargs.update(do_sample=False, num_beams=1)
    else:
        generation_kwargs.update(
            do_sample=True,
            num_return_sequences=args.num_samples,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
        )

    with torch.inference_mode():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **generation_kwargs,
        )

    results: list[str] = []
    for sequence in output:
        text = tokenizer.decode(sequence[prompt_len:], skip_special_tokens=True)
        text = text.split("<|end|>", 1)[0].strip()
        text = text.replace("<|post|>", "").strip()
        results.append(text)
    return results


def print_results(
    args: argparse.Namespace, prompt: str, replies: list[str]
) -> None:
    for index, reply in enumerate(replies, start=1):
        if args.json:
            print(
                json.dumps(
                    {"prompt": prompt, "sample": index, "reply": reply},
                    ensure_ascii=False,
                )
            )
        else:
            if args.num_samples > 1:
                print(f"--- sample {index} ---")
            print(reply)
            print()


def repl(args: argparse.Namespace, model, tokenizer) -> None:
    print("Type a post and press Enter. Commands: /gen, /reset, /posts, /quit")
    posts: list[str] = []
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not line:
            continue
        if line in ("/quit", "/exit"):
            return
        if line == "/reset":
            posts.clear()
            print("(thread reset)")
            continue
        if line == "/posts":
            for index, post in enumerate(posts, start=1):
                print(f"{index}. {post}")
            continue
        if line == "/gen":
            if not posts:
                print("(no posts yet)")
                continue
            args.post = posts
            args.prompt = None
            prompt = build_prompt(args)
            print_results(args, prompt, generate(args, model, tokenizer, prompt))
            continue
        posts.append(line)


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

    model, tokenizer = load_model_and_tokenizer(args)
    if args.interactive:
        repl(args, model, tokenizer)
        return 0

    prompt = build_prompt(args)
    if not args.post and not args.prompt and not args.prompt_file:
        log.error("Give at least one --post, --prompt or --prompt-file")
        return 2
    replies = generate(args, model, tokenizer, prompt)
    print_results(args, prompt, replies)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
