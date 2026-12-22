"""Simple local webapp for generating forum threads with option_b_40m_cont.

Run from anywhere:
    python forum_webapp/app.py

Environment variables:
    TUNGPT_CHECKPOINT  override checkpoint path
    TUNGPT_DEVICE      auto (default), cuda, or cpu
    HOST / PORT        server bind address (default 127.0.0.1:5000)

The model is loaded once at startup and reused for every request.  Generation
follows experiments/scratch_gpt/option_b_generate.ipynb: the prompt ends at
``<|post|>`` and two replies are generated iteratively, feeding the first reply
back into the thread before generating the second.
"""

from __future__ import annotations

import logging
import os
import re
import secrets
import sys
import threading
import time
from pathlib import Path
from typing import Any

import torch
from flask import Flask, jsonify, render_template, request

# --------------------------------------------------------------------------- paths

WEBAPP_DIR = Path(__file__).resolve().parent
TUNGPT_ROOT = WEBAPP_DIR.parent
SCRATCH_DIR = TUNGPT_ROOT / "experiments" / "scratch_gpt"
DEFAULT_CHECKPOINT = SCRATCH_DIR / "runs" / "option_b_40m_cont" / "final_model.pt"

if str(SCRATCH_DIR) not in sys.path:
    sys.path.insert(0, str(SCRATCH_DIR))

from common import (  # noqa: E402
    add_repo_to_path,
    generate_continuation,
    repo_root_from_arg,
    tokenizer_from_dict,
)

# --------------------------------------------------------------------------- options

# Forums are defined here (and only these values are accepted by the API).  They
# are names seen in the training corpus, ordered roughly from general to topic.
FORUMS: list[str] = [
    "المنتدى العام",
    "أرشيف المنتدى العام",
    "التسلية العامة",
    "الأسرة والطفل",
    "الاستشارات الطبية",
    "الدروس الصحية",
    "الجمال والأناقة والموضة",
    "أشهى المأكولات",
    "السياحة التونسية",
    "السياحة العالمية",
    "منتدى الشعر والأدب",
    "الديكور و التجهيزات المنزلية",
    "أرشيف المنتدى التعليمي",
    "المنتدى التعليمي",
    "الباكالوريا",
    "طلبات الشغل والإستفسارات",
    "عروض الشغل",
    "الإستشارات القانونية",
    "الإسلامي العام",
    "أرشيف منتدى الرياضة",
]

# Generation defaults copied from option_b_generate.ipynb.
NUM_ROUNDS = 2
CONTEXT_LIMIT = 1024
MAX_NEW_TOKENS = 250
TEMPERATURE = 0.5
TOP_K = 50
TOP_P = 0.95
DEFAULT_SEED = 42
REPETITION_PENALTY = 1.15
FREQUENCY_PENALTY = 0.15
PRESENCE_PENALTY = 0.0
NO_REPEAT_NGRAM_SIZE = 3
LOOP_GUARD = True
LOOP_GUARD_REPEATS = 4

STOP_MARKERS = ("<|end|>", "<|endoftext|>", "<|thread|>")
POST_MARKER = "<|post|>"
ALL_STOP_MARKERS = STOP_MARKERS + (POST_MARKER,)

MAX_TITLE_CHARS = 160

# --------------------------------------------------------------------------- model

log = logging.getLogger("forum_webapp")


class ForumModel:
    """Loads the checkpoint once and serializes access to it."""

    def __init__(self, checkpoint: Path, device: str = "auto") -> None:
        if not checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

        self.checkpoint = checkpoint
        t0 = time.perf_counter()

        repo_root = repo_root_from_arg(None)
        add_repo_to_path(repo_root)

        from src.checkpoint import (
            load_checkpoint,
            load_model_weights,
            model_state_from_checkpoint,
        )
        from src.device import resolve_device
        from src.models.factory import build_model

        ck = load_checkpoint(str(checkpoint), map_location="cpu")
        cfg = dict(ck["cfg"])
        model = build_model(cfg)
        load_model_weights(model, model_state_from_checkpoint(ck), source=str(checkpoint))
        self.device = resolve_device(device)
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer_from_dict(cfg["tokenizer"], repo_root)
        self.cfg = cfg
        self.step = ck.get("step")
        metrics = ck.get("metrics") or {}
        self.val_loss = metrics.get("val_loss")
        self.context_limit = int(cfg.get("context_length") or CONTEXT_LIMIT)
        self.num_params = sum(p.numel() for p in self.model.parameters())
        self.lock = threading.Lock()

        log.info(
            "Loaded %s | params=%s | ctx=%s | device=%s | step=%s | %.1fs",
            checkpoint,
            f"{self.num_params:,}",
            self.context_limit,
            self.device,
            self.step,
            time.perf_counter() - t0,
        )

    def info(self) -> dict[str, Any]:
        return {
            "name": "option_b_40m_cont",
            "checkpoint": str(self.checkpoint),
            "params": self.num_params,
            "context_limit": self.context_limit,
            "device": self.device,
            "step": self.step,
            "val_loss": self.val_loss,
        }

    def generate(self, forum: str, title: str, seed: int) -> dict[str, Any]:
        """Generate first + second post following the notebook's iterative loop."""
        initial_prompt = (
            f"<|thread|> forum={forum} title={title}\n{POST_MARKER}"
        )
        prompt = initial_prompt
        thread = initial_prompt
        posts: list[dict[str, Any]] = []
        ended_reason: str | None = None

        with self.lock:
            for round_idx in range(1, NUM_ROUNDS + 1):
                prompt_tokens = len(
                    self.tokenizer.encode(prompt, allowed_special="all")
                )
                room = min(CONTEXT_LIMIT, self.context_limit) - prompt_tokens
                if room <= 8:
                    ended_reason = "context_limit"
                    break
                token_budget = min(MAX_NEW_TOKENS, room)

                torch.manual_seed(seed + round_idx)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed + round_idx)

                raw, stop_reason = generate_continuation(
                    self.model,
                    self.tokenizer,
                    prompt,
                    return_stop_reason=True,
                    max_new_tokens=token_budget,
                    temperature=TEMPERATURE,
                    top_k=TOP_K,
                    top_p=TOP_P,
                    repetition_penalty=REPETITION_PENALTY,
                    frequency_penalty=FREQUENCY_PENALTY,
                    presence_penalty=PRESENCE_PENALTY,
                    no_repeat_ngram_size=NO_REPEAT_NGRAM_SIZE,
                    loop_guard=LOOP_GUARD,
                    loop_guard_repeats=LOOP_GUARD_REPEATS,
                    stop_markers=ALL_STOP_MARKERS,
                )

                reply = extract_first_post(raw)
                if not reply:
                    ended_reason = stop_reason or "empty_reply"
                    break

                # Keep the generated reply as context for the next round, exactly
                # like the notebook's iterative generation cell.
                thread = prompt + " " + reply
                posts.append(
                    {
                        "index": round_idx,
                        "text": reply,
                        "stop_reason": stop_reason,
                        "stop_reason_label": stop_reason_label(stop_reason),
                    }
                )

                if stop_reason in STOP_MARKERS:
                    ended_reason = stop_reason
                    break
                prompt = thread + "\n" + POST_MARKER

        return {
            "forum": forum,
            "title": title,
            "seed": seed,
            "posts": posts,
            "prompt": initial_prompt,
            "thread": thread,
            "ended_reason": ended_reason,
            "ended_reason_label": (
                stop_reason_label(ended_reason) if ended_reason else None
            ),
        }


# --------------------------------------------------------------------------- helpers


def extract_first_post(text: str) -> str:
    """Keep only the first post if the model wrote several in one call."""
    cut = len(text)
    for marker in STOP_MARKERS:
        pos = text.find(marker)
        if pos != -1:
            cut = min(cut, pos)
    text = text[:cut]
    parts = [part.strip() for part in text.split(POST_MARKER) if part.strip()]
    return parts[0] if parts else ""


def stop_reason_label(reason: str | None) -> str | None:
    if not reason:
        return None
    return {
        POST_MARKER: "انتقل لمنشور جديد (<|post|>)",
        "<|end|>": "نهاية الرد (<|end|>)",
        "<|endoftext|>": "نهاية النص (<|endoftext|>)",
        "<|thread|>": "موضوع جديد (<|thread|>)",
        "context_limit": "امتلأ سياق النموذج",
        "empty_reply": "رد فارغ",
    }.get(reason, reason)


_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|>]{1,32}\|>")


def clean_title(raw: Any) -> str:
    """Collapse whitespace/control chars and strip model special-token text."""
    text = " ".join(str(raw or "").split())
    text = _SPECIAL_TOKEN_RE.sub("", text)
    return text[:MAX_TITLE_CHARS].strip()


# --------------------------------------------------------------------------- app

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
app.json.ensure_ascii = False

MODEL: ForumModel | None = None


def get_model() -> ForumModel:
    global MODEL
    if MODEL is None:
        checkpoint = Path(
            os.environ.get("TUNGPT_CHECKPOINT", str(DEFAULT_CHECKPOINT))
        ).expanduser().resolve()
        device = os.environ.get("TUNGPT_DEVICE", "auto")
        MODEL = ForumModel(checkpoint, device=device)
    return MODEL


@app.get("/")
def index():
    model = get_model()
    return render_template(
        "index.html",
        forums=FORUMS,
        model=model.info(),
        defaults={
            "seed": DEFAULT_SEED,
            "max_new_tokens": MAX_NEW_TOKENS,
            "context_limit": min(CONTEXT_LIMIT, model.context_limit),
            "temperature": TEMPERATURE,
            "max_title_chars": MAX_TITLE_CHARS,
        },
    )


@app.post("/api/generate")
def api_generate():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="طلب غير صالح."), 400

    forum = payload.get("forum")
    if not isinstance(forum, str) or forum not in FORUMS:
        return jsonify(error="الرجاء اختيار منتدى من القائمة."), 400

    title = clean_title(payload.get("title"))
    if not title:
        return jsonify(error="الرجاء كتابة عنوان الموضوع."), 400

    raw_seed = payload.get("seed")
    if raw_seed is None or str(raw_seed).strip() == "":
        seed = secrets.randbelow(1_000_000)
    else:
        try:
            seed = int(str(raw_seed).strip())
        except (TypeError, ValueError):
            return jsonify(error="البذرة (seed) يجب أن تكون رقماً صحيحاً."), 400
        if not 0 <= seed <= 2_147_483_647:
            return jsonify(error="البذرة يجب أن تكون بين 0 و 2147483647."), 400

    model = get_model()
    try:
        started = time.perf_counter()
        result = model.generate(forum=forum, title=title, seed=seed)
        result["elapsed_seconds"] = round(time.perf_counter() - started, 2)
        return jsonify(result)
    except Exception:
        log.exception("Generation failed")
        return jsonify(error="حدث خطأ أثناء التوليد. راجع الطرفية (terminal) للتفاصيل."), 500


@app.errorhandler(404)
def not_found(_error):
    return jsonify(error="الصفحة غير موجودة."), 404


@app.errorhandler(405)
def method_not_allowed(_error):
    return jsonify(error="طريقة الطلب غير مسموحة."), 405


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    get_model()
    print(f"\n  tunGPT forum webapp: http://{host}:{port}\n", flush=True)
    app.run(host=host, port=port, debug=False, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
