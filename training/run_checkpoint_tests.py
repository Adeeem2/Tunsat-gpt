#!/usr/bin/env python3
"""Manual generation tests for the final downloaded tunGPT LoRA adapter.

Run from the project root::

    py training/run_checkpoint_tests.py

There are no command-line arguments: edit the constants and CASES below.

The script:
  * loads ``D:\\models\\Qwen3-1.7B-Base`` (local base weights + config),
  * loads the final adapter from ``qwen3-1,7b-tungpt-lora`` (the folder
    containing ``adapter_model.safetensors``, next to the checkpoint folders),
  * runs several Arabic-script / Arabizi / code-switching prompts,
  * prints the replies and writes them to ``training/test_outputs/`` as
    UTF-8 text and JSONL (useful when the Windows terminal cannot render
    Arabic correctly).

Notes:
  * The adapter was trained with ``special_markers=false``, so the
    ``<|thread|>``, ``<|post|>`` and ``<|end|>`` markers are ordinary text.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# ---------------------------------------------------------------------------
# Paths / model
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL_DIR = Path(r"D:\models\Qwen3-1.7B-Base")
BASE_MODEL_ID = "Qwen/Qwen3-1.7B-Base"

# Final adapter: adapter_model.safetensors + adapter_config.json + tokenizer,
# alongside the checkpoint-* folders.
ADAPTER_DIR = PROJECT_ROOT / "qwen3-1,7b-tungpt-lora"
OUTPUT_DIR = Path(__file__).resolve().parent / "test_outputs"

SPECIAL_TOKENS = ["<|thread|>", "<|post|>", "<|end|>"]

# Set this to True to also generate the same prompts without the adapter.
# It roughly doubles the runtime, so it is off by default.
COMPARE_WITH_BASE = False

# Leave empty to run every case; or list case names, e.g.
# ONLY_CASES = ["01_greeting_arabic", "02_arabizi_intro"]
ONLY_CASES: list[str] = []

# Default generation settings, overridden per case where needed.
DEFAULTS = {
    "max_new_tokens": 110,
    "num_samples": 1,
    "temperature": 0.8,
    "top_p": 0.9,
    "top_k": 50,
    "repetition_penalty": 1.1,
    "greedy": False,
    "seed": 42,
}

# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------
CASES = [
    {
        "name": "01_greeting_arabic",
        "forum": "المنتدى العام",
        "title": "أهلا بيكم",
        "posts": [
            "السلام عليكم، أنا عضو جديد في المنتدى، نحب نتعرف عليكم ونشارك معاكم في المواضيع."
        ],
        "num_samples": 2,
        "focus": "Friendly Tunisian Derja reply in Arabic script; not formal MSA.",
    },
    {
        "name": "02_arabizi_intro",
        "forum": "المنتدى العام",
        "title": "salam 3likom",
        "posts": [
            "salam 3likom, ena jdid fil forum, chnowa tnas7ouni nabda bih?"
        ],
        "focus": "Answer in Arabizi / Derja, matching the Latin-script register.",
    },
    {
        "name": "03_wifi_help",
        "forum": "الكمبيوتر والإنترنت",
        "title": "مشكل في الواي فاي",
        "posts": [
            "عندي مشكل في الواي فاي، الإنترنت يقطع كل شوية على التيليفون. شنوة الحل؟"
        ],
        "focus": "Practical help; Derja with normal technical terms.",
    },
    {
        "name": "04_football",
        "forum": "الرياضة",
        "title": "ماتش الترجي",
        "posts": [
            "شنوة رايكم في ماتش الترجي لبارح؟ أنا نشوف الحكم غلط برشا."
        ],
        "num_samples": 2,
        "focus": "Opinionated forum reply; Tunisian football register.",
    },
    {
        "name": "05_multi_post_phone",
        "forum": "الهواتف الذكية",
        "title": "نصيحة في شراء تيليفون",
        "posts": [
            "سلام، نحب نشري تيليفون جديد بميزانية 800 دينار.",
            "أنا نخمم في Redmi ولا Samsung، شنوة تنصحوني؟",
        ],
        "max_new_tokens": 140,
        "focus": "Continue a multi-post thread with a recommendation.",
    },
    {
        "name": "06_short_reaction",
        "forum": "المنتدى العام",
        "title": "خبر",
        "posts": ["سمعت إلي الأسعار باش تطلع الأسبوع الجاي."],
        "max_new_tokens": 80,
        "focus": "Short, natural reaction; no long assistant-style answer.",
    },
    {
        "name": "07_code_switch",
        "forum": "المنتدى العام",
        "title": "probleme PC",
        "posts": [
            "salam, 3andi problème fi PC, yekhdem behi ama yfarre9 fi les jeux. chkoun 3andou idée?"
        ],
        "focus": "Handle Arabizi + French code-switching without switching to English.",
    },
    {
        "name": "08_long_thread",
        "forum": "المنتدى العام",
        "title": "قصة",
        "posts": [
            "أنا من عامين بديت نتعلم البرمجة وحدي.",
            "البداية كانت صعيبة برشا، خاصة كيف نلقى مشاكل في الإعدادات.",
            "اليوم نحب نعاون أي واحد مبتدئ، اسألوني أي حاجة.",
        ],
        "max_new_tokens": 160,
        "focus": "Follow a longer thread and continue in the same voice.",
    },
    {
        "name": "09_greedy",
        "forum": "المنتدى العام",
        "title": "القهوة",
        "posts": ["شنوة رايكم في القهوة التونسية؟"],
        "max_new_tokens": 80,
        "greedy": True,
        "focus": "Deterministic greedy output; checks the adapter is actually loaded.",
    },
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def build_prompt(case: dict) -> str:
    header = f"<|thread|> forum={case['forum']}"
    if case.get("title"):
        header += f" title={case['title']}"
    lines = [header]
    lines.extend(f"<|post|> {post}" for post in case.get("posts", []))
    lines.append("<|post|>")
    return "\n".join(lines)


def text_metrics(text: str) -> dict:
    letters = [ch for ch in text if ch.isalpha()]
    arabic = sum(1 for ch in letters if "\u0600" <= ch <= "\u06ff")
    latin = sum(1 for ch in letters if ch.isascii())
    words = text.split()
    return {
        "chars": len(text),
        "words": len(words),
        "arabic_letter_ratio": round(arabic / len(letters), 3) if letters else 0.0,
        "latin_letter_ratio": round(latin / len(letters), 3) if letters else 0.0,
        "distinct_word_ratio": (
            round(len(set(words)) / len(words), 3) if words else 0.0
        ),
        "empty": not bool(text.strip()),
    }


def _special_markers_from_run_config() -> bool:
    path = ADAPTER_DIR / "run_config.json"
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return bool(data.get("special_markers", False))


def _check_paths() -> None:
    if not BASE_MODEL_DIR.exists():
        raise SystemExit(f"Base model directory not found: {BASE_MODEL_DIR}")
    weight_files = list(BASE_MODEL_DIR.glob("*.safetensors")) + list(
        BASE_MODEL_DIR.glob("pytorch_model*.bin")
    )
    if not weight_files:
        raise SystemExit(
            f"No model weights found in {BASE_MODEL_DIR}. "
            "Expected model.safetensors or pytorch_model*.bin."
        )
    if not ADAPTER_DIR.exists():
        raise SystemExit(f"Adapter directory not found: {ADAPTER_DIR}")
    if not (ADAPTER_DIR / "adapter_config.json").exists():
        raise SystemExit(f"No adapter_config.json in {ADAPTER_DIR}")
    adapter_weights = list(ADAPTER_DIR.glob("adapter_model.*"))
    if not adapter_weights:
        raise SystemExit(f"No adapter_model.* found in {ADAPTER_DIR}")


def load_model():
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "Missing Python packages. Install the inference stack first:\n"
            "  py -m pip install \"transformers>=4.51,<5\" \"peft>=0.13,<1\" accelerate\n"
            f"Original error: {exc}"
        ) from exc

    _check_paths()

    if torch.cuda.is_available():
        major, _minor = torch.cuda.get_device_capability()
        dtype = torch.bfloat16 if major >= 8 else torch.float16
        device = torch.device("cuda")
        print(f"Device: {torch.cuda.get_device_name(0)} (capability {major}.x)")
    else:
        dtype = torch.float32
        device = torch.device("cpu")
        print(
            "WARNING: no CUDA device found. The 1.7B model will run on CPU; "
            "generation will be slow."
        )

    # The downloaded base directory may contain only model.safetensors.  A
    # config is required to instantiate the architecture; fetch only the small
    # config file from the Hub if the local one is absent.
    config_path = BASE_MODEL_DIR / "config.json"
    if config_path.exists():
        config = AutoConfig.from_pretrained(BASE_MODEL_DIR, local_files_only=True)
    else:
        print(
            "[info] config.json is missing from the local base directory; "
            "downloading the config (not the weights) from Hugging Face."
        )
        try:
            config = AutoConfig.from_pretrained(BASE_MODEL_ID)
        except Exception as exc:
            raise SystemExit(
                "Could not download config.json for the base model.\n"
                f"Download it manually from:\n  {BASE_MODEL_ID}/raw/main/config.json\n"
                f"and save it as: {config_path}\n"
                f"Original error: {exc}"
            ) from exc

    print(f"Base model: {BASE_MODEL_DIR}")
    print(f"Adapter:    {ADAPTER_DIR}")
    print(f"dtype:      {dtype}")

    try:
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_DIR,
            config=config,
            torch_dtype=dtype,
            attn_implementation="eager",  # safest on T4 / older GPUs
            local_files_only=True,
        )
    except Exception as exc:
        raise SystemExit(
            "Could not load the base weights from the local directory.\n"
            f"Directory: {BASE_MODEL_DIR}\n"
            "Make sure model.safetensors is complete and that config.json "
            "exists there (or that Hugging Face is reachable).\n"
            f"Original error: {exc}"
        ) from exc
    model.to(device)
    model.eval()

    # The adapter folder contains the tokenizer that was used for training.
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            ADAPTER_DIR, local_files_only=True, trust_remote_code=False
        )
    except Exception:
        print(
            "[warn] adapter tokenizer could not be loaded; falling back to "
            "the base model tokenizer."
        )
        tokenizer = AutoTokenizer.from_pretrained(
            BASE_MODEL_ID, trust_remote_code=False
        )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    special_markers = _special_markers_from_run_config()
    print(f"special markers: {special_markers}")
    if special_markers:
        tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
        model.resize_token_embeddings(len(tokenizer))

    from peft import PeftModel  # already imported above; kept explicit for clarity

    model = PeftModel.from_pretrained(model, str(ADAPTER_DIR))
    model.to(device)
    model.eval()
    model.config.use_cache = True

    state_path = ADAPTER_DIR / "trainer_state.json"
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            print(
                f"Adapter step: {state.get('global_step')} | "
                f"epoch: {state.get('epoch')}"
            )
            history = state.get("log_history", [])
            losses = [row["loss"] for row in history if "loss" in row]
            if losses:
                print(f"Last logged train loss: {losses[-1]}")
        except (OSError, json.JSONDecodeError):
            pass

    return model, tokenizer, special_markers


def generate_replies(model, tokenizer, prompt: str, config: dict) -> list[str]:
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = encoded["input_ids"].to(model.device)
    attention_mask = encoded["attention_mask"].to(model.device)
    prompt_len = input_ids.shape[-1]

    class StopOnEndMarker(StoppingCriteria):
        def __call__(self, current_ids, scores, **kwargs) -> bool:  # noqa: ANN001
            generated = current_ids[:, prompt_len:].cpu()
            texts = tokenizer.batch_decode(generated, skip_special_tokens=False)
            return all("<|end|>" in text for text in texts)

    kwargs = {
        "max_new_tokens": int(config["max_new_tokens"]),
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "stopping_criteria": StoppingCriteriaList([StopOnEndMarker()]),
    }

    if config["greedy"]:
        kwargs.update(do_sample=False, num_beams=1)
    else:
        kwargs.update(
            do_sample=True,
            num_return_sequences=int(config["num_samples"]),
            temperature=float(config["temperature"]),
            top_p=float(config["top_p"]),
            top_k=int(config["top_k"]),
            repetition_penalty=float(config["repetition_penalty"]),
        )

    torch.manual_seed(int(config["seed"]))
    with torch.inference_mode():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs,
        )

    replies: list[str] = []
    for sequence in output:
        text = tokenizer.decode(
            sequence[prompt_len:], skip_special_tokens=True
        )
        text = text.split("<|end|>", 1)[0]
        for marker in ("<|post|>", "<|thread|>"):
            text = text.replace(marker, " ")
        text = " ".join(text.split()).strip()
        replies.append(text)
    return replies


def render_report(records: list[dict], metadata: dict) -> str:
    lines = [
        "tunGPT final adapter generation tests",
        "=" * 100,
        f"base model:  {metadata['base_model']}",
        f"adapter:     {metadata['adapter']}",
        f"training epoch: {metadata.get('epoch')}",
        f"dtype:       {metadata['dtype']}",
        f"special markers: {metadata['special_markers']}",
        f"generated:   {metadata['generated_at']}",
        "",
    ]
    for record in records:
        lines.append("=" * 100)
        lines.append(f"CASE: {record['name']}")
        lines.append(f"focus: {record['focus']}")
        lines.append(
            "settings: "
            + json.dumps(record["settings"], ensure_ascii=False, sort_keys=True)
        )
        lines.append("PROMPT:")
        lines.append(record["prompt"])
        lines.append("REPLIES (adapter):")
        for index, (reply, metrics) in enumerate(
            zip(record["replies"], record["metrics"]), start=1
        ):
            lines.append(f"[{index}] {reply}")
            lines.append(f"    metrics: {json.dumps(metrics, ensure_ascii=False)}")
        if record.get("base_replies"):
            lines.append("REPLIES (base model, adapter disabled):")
            for index, reply in enumerate(record["base_replies"], start=1):
                lines.append(f"[{index}] {reply}")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass

    model, tokenizer, special_markers = load_model()

    metadata = {
        "base_model": str(BASE_MODEL_DIR),
        "adapter": str(ADAPTER_DIR),
        "epoch": None,
        "dtype": str(next(model.parameters()).dtype),
        "special_markers": special_markers,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    run_config_path = ADAPTER_DIR / "run_config.json"
    if run_config_path.exists():
        try:
            run_config = json.loads(run_config_path.read_text(encoding="utf-8"))
            metrics = run_config.get("train_metrics", {})
            if "epoch" in metrics:
                metadata["epoch"] = metrics["epoch"]
        except (OSError, json.JSONDecodeError):
            pass

    records: list[dict] = []
    for case in CASES:
        if ONLY_CASES and case["name"] not in ONLY_CASES:
            continue
        config = {**DEFAULTS, **case}
        prompt = build_prompt(config)

        print("\n" + "=" * 100)
        print(f"CASE: {case['name']}")
        print(f"focus: {case.get('focus', '')}")
        print(prompt)
        print("-" * 100)

        replies = generate_replies(model, tokenizer, prompt, config)
        metrics = [text_metrics(reply) for reply in replies]

        base_replies = None
        if COMPARE_WITH_BASE:
            disable_adapter = getattr(model, "disable_adapter", None)
            if disable_adapter is None:
                print("[warn] adapter cannot be disabled; skipping base comparison.")
            else:
                with disable_adapter():
                    base_replies = generate_replies(
                        model, tokenizer, prompt, {**config, "num_samples": 1}
                    )

        record = {
            "name": case["name"],
            "focus": case.get("focus", ""),
            "forum": case["forum"],
            "title": case.get("title", ""),
            "posts": case.get("posts", []),
            "prompt": prompt,
            "settings": {
                key: config[key]
                for key in (
                    "max_new_tokens",
                    "num_samples",
                    "temperature",
                    "top_p",
                    "top_k",
                    "repetition_penalty",
                    "greedy",
                    "seed",
                )
            },
            "replies": replies,
            "metrics": metrics,
        }
        if base_replies is not None:
            record["base_replies"] = base_replies
        records.append(record)

        for index, (reply, metric) in enumerate(zip(replies, metrics), start=1):
            print(f"[{index}] {reply}")
            print(f"    {json.dumps(metric, ensure_ascii=False)}")
        if base_replies:
            for index, reply in enumerate(base_replies, start=1):
                print(f"[base {index}] {reply}")

    if not records:
        raise SystemExit("No test cases selected.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    text_path = OUTPUT_DIR / f"final_adapter_tests_{stamp}.txt"
    jsonl_path = OUTPUT_DIR / f"final_adapter_tests_{stamp}.jsonl"

    report = render_report(records, metadata)
    text_path.write_text(report + "\n", encoding="utf-8")
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("\n" + "=" * 100)
    print(f"Report: {text_path}")
    print(f"JSONL:  {jsonl_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
