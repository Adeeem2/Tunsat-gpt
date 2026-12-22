# -*- coding: utf-8 -*-
"""Generate training/kaggle_qwen_cpt.ipynb from the local training scripts.

Usage:  py tools/make_kaggle_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN_SRC = (ROOT / "training" / "train_cpt_qlora.py").read_text(encoding="utf-8")
SAMPLE_SRC = (ROOT / "training" / "sample.py").read_text(encoding="utf-8")
if not TRAIN_SRC.endswith("\n"):
    TRAIN_SRC += "\n"
if not SAMPLE_SRC.endswith("\n"):
    SAMPLE_SRC += "\n"

cells = []


def md(text: str) -> None:
    cells.append(
        {
            "cell_type": "markdown",
            "id": f"md-{len(cells):02d}",
            "metadata": {},
            "source": text.splitlines(keepends=True),
        }
    )


def code(text: str) -> None:
    cells.append(
        {
            "cell_type": "code",
            "id": f"code-{len(cells):02d}",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": text.splitlines(keepends=True),
        }
    )


md(r"""# tunGPT — Qwen continued pretraining (Kaggle)

Self-contained: the notebook writes `train_cpt_qlora.py` and `sample.py` itself, so the only thing you upload is the **corpus dataset**.

**Before you run**

1. Build the corpus locally:

   ```powershell
   python tools/build_lm_corpus.py --input data/threads.jsonl --out-dir data/lm
   ```

2. Upload `data/lm/train.jsonl` (and `val.jsonl` if present) as a **private Kaggle dataset**.
3. **Add Input** → that dataset.
4. Settings → Accelerator → **GPU T4 x2** (or P100), Internet → **On**.
5. Run the cells top to bottom.

The default is `Qwen/Qwen3-1.7B-Base` in fp16 LoRA — fast on a T4 and ~4 GB of VRAM. Kaggle's T4 image faults in bitsandbytes 4-bit, so quantization is off; set `LOAD_IN_4BIT = True` only on an Ampere+ GPU (A100, 4090), where `Qwen/Qwen3-4B-Base` also fits comfortably.

Every command writes a log to `/kaggle/working/logs/`. If a cell fails, the last 60 lines are reprinted at the bottom of that cell, and the full log stays on disk.""")

code(r"""# 1) Install the training stack. Kaggle already provides CUDA-enabled torch.
import importlib
import subprocess
import sys

PACKAGES = [
    "transformers>=4.51,<5",
    "datasets>=2.20,<4",
    "accelerate>=0.34",
    "peft>=0.13,<1",
    "bitsandbytes>=0.43",
    "sentencepiece",
    "protobuf",
]
print("Installing:", " ".join(PACKAGES))
# check the result by hand: pip -q prints the useful part to stderr on failure.
install = subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "--upgrade", *PACKAGES],
    capture_output=True,
    text=True,
)
if install.returncode != 0:
    print(install.stdout[-3000:])
    print(install.stderr[-3000:])
    raise RuntimeError(
        "pip install failed (output above). Is Internet enabled in "
        "Settings -> Internet?"
    )
print("pip install OK")

for name in ("torch", "transformers", "datasets", "peft", "accelerate", "bitsandbytes"):
    try:
        module = importlib.import_module(name)
        print(f"{name:14s} {getattr(module, '__version__', '?')}")
    except Exception as exc:
        print(f"{name:14s} FAILED: {exc}")

from transformers.models.auto.configuration_auto import CONFIG_MAPPING

registered = "qwen3" in CONFIG_MAPPING
print("\nqwen3 registered:", registered)
if not registered:
    raise RuntimeError(
        "transformers is too old for Qwen3 (needs >= 4.51). "
        "Run -> Restart Session, then rerun this cell; the pip upgrade only "
        "takes effect in a fresh kernel."
    )""")

code(r"""# 2) Configuration
from pathlib import Path

MODEL_NAME = "Qwen/Qwen3-1.7B-Base"  # 4B is stronger but ~5x slower on a T4
SEQ_LEN = 2048
MAX_THREAD_TOKENS = 32768
PER_DEVICE_BATCH = 1
GRAD_ACCUM = 16
LEARNING_RATE = 1e-4
EPOCHS = 1
MAX_TRAIN_TOKENS = 0                # 0 = all; 60_000_000 for a shorter run
QUICK_RUN = False
LORA_R = 64
LORA_ALPHA = 128
SAVE_STEPS = 500
EVAL_STEPS = 500
LOGGING_STEPS = 10
NUM_PROC = 1                        # keep 1: num_proc>1 breaks on Kaggle's Python 3.13
                                    # (filelock fork audit -> BufferError, workers die)
DATALOADER_WORKERS = 0              # 0 = no fork() in the training loop
LOAD_IN_4BIT = False                # T4 + torch cu130: bnb 4-bit faults with an illegal
                                    # memory access. fp16 LoRA fits 4B on a 16 GB T4.
ATTN_IMPL = "eager"                 # "eager" avoids the SDPA illegal-memory-access crash on T4
OPTIMIZER = "auto"                  # "auto" = adamw_torch; "adafactor" saves ~4 GB on embeddings
DTYPE = "auto"                      # "auto": bf16 only on native Ampere+ (cap >= 8), else fp16.
                                    # On a T4, torch's is_bf16_supported() returns True via
                                    # EMULATION, which is ~10-30x slower. Don't use bf16 on T4.
MAX_VAL_BLOCKS = 128                # eval on a slice (0 = whole val split; very slow every EVAL_STEPS)
EVAL_BATCH = 1                      # eval logits are fp32: batch x 2048 x 151672 x 4 bytes (~1.24 GB)
SPECIAL_MARKERS = False             # False = markers stay plain text and only LoRA is trained;
                                    # True = new single tokens + full embed/lm_head training
SINGLE_GPU = True                   # True pins GPU 0. False exposes both T4s (DataParallel);
                                    # then PER_DEVICE_BATCH=2 splits 1 sample per GPU.
GRAD_CHECKPOINT = True              # False is ~20-30% faster but uses more activation VRAM.
MAX_STEPS = 0                       # 0 = use EPOCHS. Set e.g. 500 to stop after 500 optimizer
                                    # steps; resume next session with a larger MAX_STEPS.

import os
# Reduces allocator fragmentation; inherited by the training subprocess.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
RESUME = "auto"                     # "auto" resumes the latest checkpoint; None = fresh
RUN_DRY_RUN = True                  # 20-step sanity check before the long run
DRY_RUN_TOKENS = 1_000_000

OUTPUT_DIR = Path("/kaggle/working/qwen3-1.7b-tungpt-lora")
SCRIPT_PATH = Path("/kaggle/working/train_cpt_qlora.py")
SAMPLE_PATH = Path("/kaggle/working/sample.py")

# Optional manual overrides; leave as None to auto-detect under /kaggle/input.
TRAIN_FILE = None
VAL_FILE = None

print("model:  ", MODEL_NAME)
print("output: ", OUTPUT_DIR)
print("4-bit:  ", LOAD_IN_4BIT)
print("batch:  ", PER_DEVICE_BATCH, "x accum", GRAD_ACCUM,
      "| single-gpu:", SINGLE_GPU, "| grad-checkpoint:", GRAD_CHECKPOINT)
print("max_steps:", MAX_STEPS, "| special-markers:", SPECIAL_MARKERS)""")

code(r'''# 3) Helper: run a command, stream its output live, keep the full log on disk.
import subprocess
from pathlib import Path

LOG_DIR = Path("/kaggle/working/logs")

def run_logged(cmd, log_name, check=True, tail=60):
    """Run cmd, echo stdout+stderr live, and save everything to LOG_DIR/log_name."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / log_name
    recent = []
    printable = [str(part) for part in cmd]
    print("$", " ".join(printable), "\n", flush=True)
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.Popen(
            printable,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,   # keep tracebacks in the same stream
            text=True,
            errors="replace",
            bufsize=1,
        )
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
            recent.append(line.rstrip("\n"))
            if len(recent) > tail:
                recent.pop(0)
        proc.wait()
    if proc.returncode != 0:
        print(f"\n--- last {len(recent)} lines (full log: {log_path}) ---")
        print("\n".join(recent))
        if check:
            detail = "\n".join(recent[-25:])
            raise RuntimeError(
                f"command exited {proc.returncode}; full log: {log_path}\n"
                f"--- tail ---\n{detail}"
            )
    return proc.returncode


def require_gpu():
    """Fail fast with an actionable message instead of a bitsandbytes error."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA device visible. Set Settings -> Accelerator -> GPU T4 x2 or "
            "P100, then Run -> Restart Session and rerun from cell 1. "
            f"(torch={torch.__version__}, built for CUDA {torch.version.cuda})"
        )
    print("GPU:", torch.cuda.get_device_name(0))
''')

code(r"""# 4) Find the corpus (auto-detect, including a zip upload)
import zipfile
from pathlib import Path

def _files(name):
    return [p for p in Path("/kaggle/input").rglob(name) if p.is_file()]

def _pick_val(parent):
    for name in ("val.jsonl", "val.jsonl.gz", "val.json"):
        hits = [p for p in parent.glob(name) if p.is_file()]
        if hits:
            return hits[0]
    return None

def find_corpus():
    for name in ("train.jsonl", "train.jsonl.gz", "train.json"):
        hits = _files(name)
        if hits:
            train = sorted(hits, key=lambda p: len(str(p)))[0]
            return train, _pick_val(train.parent)

    # Fallback: a zip that contains train.jsonl
    for archive in Path("/kaggle/input").rglob("*.zip"):
        try:
            with zipfile.ZipFile(archive) as zf:
                names = zf.namelist()
                if not any(n.endswith(("train.jsonl", "train.jsonl.gz")) for n in names):
                    continue
                dest = Path("/kaggle/working/corpus")
                dest.mkdir(parents=True, exist_ok=True)
                zf.extractall(dest)
        except zipfile.BadZipFile:
            continue
        for name in ("train.jsonl", "train.jsonl.gz", "train.json"):
            hits = list(dest.rglob(name))
            if hits:
                return hits[0], _pick_val(hits[0].parent)
    return None, None

if TRAIN_FILE is None:
    TRAIN_FILE, VAL_FILE = find_corpus()
else:
    TRAIN_FILE = Path(TRAIN_FILE)
    VAL_FILE = Path(VAL_FILE) if VAL_FILE else None

assert TRAIN_FILE and Path(TRAIN_FILE).exists(), (
    "No train.jsonl found under /kaggle/input. Add the corpus dataset in "
    "'Add Input', or set TRAIN_FILE manually in the config cell."
)

print("TRAIN:", TRAIN_FILE, f"({Path(TRAIN_FILE).stat().st_size / 1e9:.2f} GB)")
print("VAL:  ", VAL_FILE if VAL_FILE else "(none)")""")

code(r"""# 5) Corpus sanity check: schema, size, markers
import json
from pathlib import Path

MARKERS = ("<|forum|>", "<|title|>", "<|post|>", "<|end|>")

def first_rows(path, n=2):
    rows = []
    with Path(path).open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if len(rows) >= n:
                break
    return rows

for label, path in (("train", TRAIN_FILE), ("val", VAL_FILE)):
    if not path:
        print(f"{label}: (none)")
        continue
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(f"{label} file is missing or empty: {path}")
    rows = first_rows(path)
    if not rows:
        raise ValueError(f"{label} has no JSON lines: {path}")
    keys = list(rows[0])
    text = rows[0].get("text", "")
    print(f"{label}: {path} | {path.stat().st_size / 1e9:.2f} GB | keys={keys} | row0={len(text)} chars")
    if "text" not in keys:
        raise KeyError(f"{label} rows have no 'text' field; keys={keys}")
    if not text.strip():
        raise ValueError(f"{label} row 0 has an empty 'text' field")
    print("  preview:", repr(text[:200]))
    absent = [marker for marker in MARKERS if marker not in text]
    if absent:
        print("  WARNING: markers missing from row 0:", absent)""")

code(r"""# 6) Optional: restore checkpoints from a previous session's output
import shutil
from pathlib import Path

RESTORE_CHECKPOINTS = True

def _find_checkpoints():
    hits = [
        p for p in Path("/kaggle/input").rglob("checkpoint-*")
        if p.is_dir() and (p / "trainer_state.json").exists()
    ]
    def _step(p):
        tail = p.name.rsplit("-", 1)[-1]
        return int(tail) if tail.isdigit() else -1
    return sorted(hits, key=_step)

if RESTORE_CHECKPOINTS:
    local = list(OUTPUT_DIR.glob("checkpoint-*")) if OUTPUT_DIR.exists() else []
    if local:
        print("checkpoints already present:", [p.name for p in local])
    else:
        previous = _find_checkpoints()
        if previous:
            src = previous[-1]
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src, OUTPUT_DIR / src.name, dirs_exist_ok=True)
            print("restored", src, "->", OUTPUT_DIR / src.name)
            print("RESUME = 'auto' will continue from it.")
        else:
            print("No previous checkpoint under /kaggle/input (fresh run).")""")

code("%%writefile /kaggle/working/train_cpt_qlora.py\n" + TRAIN_SRC)

code("%%writefile /kaggle/working/sample.py\n" + SAMPLE_SRC)

code(r"""# 7) Environment check
import socket
import subprocess

import torch
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
    print("capability:", torch.cuda.get_device_capability(0))
    print("is_bf16_supported:", torch.cuda.is_bf16_supported(),
          "(includes software emulation on T4 = slow; script uses fp16 there)")
print("qwen3 registered:", "qwen3" in CONFIG_MAPPING)
try:
    import bitsandbytes as bnb
    print("bitsandbytes:", bnb.__version__)
except Exception as exc:
    print("bitsandbytes: FAILED", exc)
print("training script:", SCRIPT_PATH, SCRIPT_PATH.exists())
print("sampling script:", SAMPLE_PATH, SAMPLE_PATH.exists())

try:
    socket.create_connection(("huggingface.co", 443), timeout=5)
    print("internet: OK (needed to download the base model)")
except OSError as exc:
    print("internet: BLOCKED - enable it in Settings -> Internet")
    print("reason:", exc)""")

code(r"""# 8) Dry run (20 steps). Log: /kaggle/working/logs/dryrun.log
import shutil
import sys

if RUN_DRY_RUN:
    require_gpu()
    dry_dir = Path("/kaggle/working/dryrun")
    shutil.rmtree(dry_dir, ignore_errors=True)
    cmd = [
        sys.executable, SCRIPT_PATH,
        "--model", MODEL_NAME,
        "--train-file", TRAIN_FILE,
        "--output-dir", dry_dir,
        "--seq-len", SEQ_LEN,
        "--max-thread-tokens", MAX_THREAD_TOKENS,
        "--per-device-batch-size", PER_DEVICE_BATCH,
        "--gradient-accumulation-steps", 1,   # tick the bar every step in the dry run
        "--logging-steps", 1,
        "--dataloader-num-workers", 0,
        "--learning-rate", LEARNING_RATE,
        "--num-proc", 1,   # 1 avoids fork/RAM problems while debugging
        "--dry-run",
        "--max-train-tokens", DRY_RUN_TOKENS,
        "--attn-implementation", ATTN_IMPL,
        "--dtype", DTYPE,
        "--max-val-blocks", min(MAX_VAL_BLOCKS, 8),  # still exercises eval (and catches logit OOM)
        "--per-device-eval-batch-size", EVAL_BATCH,
        "--special-markers" if SPECIAL_MARKERS else "--no-special-markers",
        "--load-in-4bit" if LOAD_IN_4BIT else "--no-load-in-4bit",
        "--single-gpu" if SINGLE_GPU else "--no-single-gpu",
        "--gradient-checkpointing" if GRAD_CHECKPOINT else "--no-gradient-checkpointing",
    ]
    if VAL_FILE:
        cmd += ["--val-file", VAL_FILE]
    run_logged(cmd, "dryrun.log")
    shutil.rmtree(dry_dir, ignore_errors=True)
    print("Dry run OK.")
else:
    print("RUN_DRY_RUN is False; skipping the dry run.")""")

code(r"""# 9) Full training. Log: /kaggle/working/logs/train.log
import sys

require_gpu()

cmd = [
    sys.executable, SCRIPT_PATH,
    "--model", MODEL_NAME,
    "--train-file", TRAIN_FILE,
    "--output-dir", OUTPUT_DIR,
    "--seq-len", SEQ_LEN,
    "--max-thread-tokens", MAX_THREAD_TOKENS,
    "--per-device-batch-size", PER_DEVICE_BATCH,
    "--gradient-accumulation-steps", GRAD_ACCUM,
    "--learning-rate", LEARNING_RATE,
    "--num-train-epochs", EPOCHS,
    "--lora-r", LORA_R,
    "--lora-alpha", LORA_ALPHA,
    "--save-steps", SAVE_STEPS,
    "--eval-steps", EVAL_STEPS,
    "--logging-steps", LOGGING_STEPS,
    "--num-proc", NUM_PROC,
    "--dataloader-num-workers", DATALOADER_WORKERS,
    "--optim", OPTIMIZER,
    "--report-to", "none",
    "--attn-implementation", ATTN_IMPL,
    "--dtype", DTYPE,
    "--max-val-blocks", MAX_VAL_BLOCKS,
    "--per-device-eval-batch-size", EVAL_BATCH,
    "--special-markers" if SPECIAL_MARKERS else "--no-special-markers",
    "--load-in-4bit" if LOAD_IN_4BIT else "--no-load-in-4bit",
    "--single-gpu" if SINGLE_GPU else "--no-single-gpu",
    "--gradient-checkpointing" if GRAD_CHECKPOINT else "--no-gradient-checkpointing",
]

if VAL_FILE:
    cmd += ["--val-file", VAL_FILE]

max_tokens = 60_000_000 if QUICK_RUN else MAX_TRAIN_TOKENS
if max_tokens:
    cmd += ["--max-train-tokens", max_tokens]
if QUICK_RUN:
    cmd += ["--max-steps", "200"]
elif MAX_STEPS:
    cmd += ["--max-steps", str(MAX_STEPS)]

if RESUME == "auto":
    if any(OUTPUT_DIR.glob("checkpoint-*")):
        cmd += ["--resume-from-checkpoint", "auto"]
        print("Resuming from the latest checkpoint.")
    else:
        print("No checkpoint found; starting a fresh run.")
elif RESUME:
    cmd += ["--resume-from-checkpoint", RESUME]

run_logged(cmd, "train.log")""")

code(r"""# 10) Zip the adapter for download
import shutil
from pathlib import Path

if OUTPUT_DIR.exists():
    archive_path = Path(str(OUTPUT_DIR) + ".zip")
    archive_path.unlink(missing_ok=True)
    archive = shutil.make_archive(str(OUTPUT_DIR), "zip", OUTPUT_DIR)
    print("Adapter:", OUTPUT_DIR)
    print("Zip:    ", archive, f"({Path(archive).stat().st_size / 1e9:.2f} GB)")
    print("Download it from the notebook's Output tab.")
else:
    print("No output directory yet; run the training cell first.")""")

code(r"""# 11) Generate a few replies from the adapter. Log: logs/sample.log
import sys

sample_cmd = [
    sys.executable, SAMPLE_PATH,
    "--model", MODEL_NAME,
    "--adapter", OUTPUT_DIR,
    "--forum", "المنتدى العام",
    "--title", "سؤال",
    "--post", "نحب نعرف شنوة رايكم في الموضوع هذا",
    "--num-samples", "3",
    "--temperature", "0.8",
    "--top-p", "0.9",
    "--attn-implementation", ATTN_IMPL,
    "--special-markers" if SPECIAL_MARKERS else "--no-special-markers",
]
run_logged(sample_cmd, "sample.log")

# If you merged the adapter into a standalone model, use:
#   --model /kaggle/working/qwen-tungpt-lora-merged
# and drop --adapter.""")

code(r"""# 12) Inspect the logs after a failure (they survive even if Kaggle truncates output)
from pathlib import Path

for name in ("dryrun.log", "train.log", "sample.log"):
    path = LOG_DIR / name
    if not path.exists():
        print(f"===== {name}: not written =====")
        continue
    text = path.read_text(encoding="utf-8", errors="replace")
    print(f"===== {name}: {path.stat().st_size} bytes, last 4000 chars =====")
    print(text[-4000:])
""")

md(r"""## Troubleshooting

Each `run_logged` failure reprints the last 60 log lines and raises a `RuntimeError` whose message *also* contains the last 25, so a copy-pasted traceback is enough to diagnose it. Cell 12 dumps the logs on demand.

| Symptom in `logs/*.log` | Cause | Fix |
|---|---|---|
| `KeyError: 'qwen3'`, `model type qwen3 not supported` | transformers < 4.51 (install silently failed) | Restart the session, rerun cell 1 |
| `bitsandbytes` import / `libcusparse` / `No GPU found` | bnb/CUDA mismatch | Restart the session, rerun cell 1 |
| tqdm sits at `0/20` | the bar counts optimizer steps: with `GRAD_ACCUM = 16` one tick needs 16 micro-batches | check `nvidia-smi`; the dry run uses accumulation 1 |
| `CUDA error: an illegal memory access` in `sdpa_attention` | fused SDPA kernel faults on T4 / sm_75 | Keep `ATTN_IMPL = "eager"` |
| same, but in `silu` / `gate_proj` / `MatMul4Bit` | bitsandbytes 4-bit kernels vs torch cu130 | Keep `LOAD_IN_4BIT = False` |
| `BufferError: Existing exports of data` during `tokenize` | `datasets` fork bug on Kaggle's Python 3.13 | Keep `NUM_PROC = 1` |
| `Could not find cuda drivers` | no GPU attached to the session | Settings → Accelerator → GPU, restart |
| `out of memory` in `ReduceAddCoalesced` | Trainer wrapped the model in DataParallel on T4 x2 (only likely if `SPECIAL_MARKERS = True`) | keep `SINGLE_GPU = True`, or keep `SPECIAL_MARKERS = False` / lower batch |
| `Tried to allocate ~9.3 GiB` in `ForCausalLMLoss` (`logits.float()`) | eval logits fp32 with batch 8 | `EVAL_BATCH = 1` (now default) and `MAX_VAL_BLOCKS = 128` |
| ~12–200 s per micro-batch on T4 | bf16 software emulation (`is_bf16_supported()` is True on T4) | `DTYPE = "auto"` picks fp16 on cap < 8 |
| `CUDA out of memory` during load | another process holds the GPU | Check `nvidia-smi`, restart the session |
| `CUDA out of memory` mid-training | activations or AdamW states on the embeddings | `SEQ_LEN = 1024` or `OPTIMIZER = "adafactor"` |
| `Killed`, exit `-9` / `137` | system RAM, not VRAM | Set `NUM_PROC = 1` |
| `ArrowInvalid`, empty table | `train.jsonl` is 0 bytes or wrong path | Rerun cell 4/5, check `Add Input` |
| `KeyError: 'text'` | corpus built with a different schema | Rebuild with `tools/build_lm_corpus.py` |

## Notes

- **Output:** `/kaggle/working/qwen-tungpt-lora` holds the adapter, tokenizer, `run_config.json`, and checkpoints. Download the zip from the **Output** tab.
- **Resume inside one session:** rerun the config/data cells with `RESUME = "auto"`; checkpoints are written every `SAVE_STEPS` steps.
- **Resume across sessions:** `/kaggle/working` is wiped when a session ends. Use **Save Version → Save & Run All**, then add that version's output as an input dataset; cell 6 copies the newest `checkpoint-*` back into `OUTPUT_DIR`.
- **Quantization:** Kaggle's T4 image ships `torch 2.11.0+cu130`, where bitsandbytes 4-bit faults with an illegal memory access. The notebook therefore runs **fp16 LoRA** (`LOAD_IN_4BIT = False`), which needs ≈11 GB for 4B and fits a T4. Set it back to `True` only on an Ampere+ GPU (A100/4090).
- **Speed:** a full 338M-token epoch is ~135 h on one T4 (~47 s/optimizer step, ~2.95 s/micro-batch with fp16). Knobs: set `GRAD_CHECKPOINT = False` (~20–30% faster if VRAM allows), `PER_DEVICE_BATCH = 2` (better T4 utilisation), or `SEQ_LEN = 1024` (cheaper eager attention). Test each change with the 20-step dry run and compare `it/s`.
- **9-hour limit / multi-session:** keep `MAX_TRAIN_TOKENS = 0` and use `MAX_STEPS` (e.g. `500` ≈ 6.5 h) to stop; on resume with a larger `MAX_STEPS`, Trainer skips batches already trained and continues through the same epoch. Do **not** combine resume with a small `MAX_TRAIN_TOKENS`: that truncates the dataset and ends the epoch early. `/kaggle/working` is wiped when a session ends: use **Save Version → Save & Run All**, then add that version's output as an input dataset; cell 6 copies the newest `checkpoint-*` back into `OUTPUT_DIR`.
- **T4 x2:** `SINGLE_GPU = True` (default) trains on GPU 0 only. Set `SINGLE_GPU = False` and `PER_DEVICE_BATCH = 2` to test DataParallel across both T4s; with trainable embeddings disabled the old gradient-buffer OOM is gone, but verify both GPUs are busy and watch VRAM in the dry run. `DTYPE = "auto"` picks fp16 on anything older than Ampere (capability < 8) because torch's `is_bf16_supported()` now includes software emulation, which reports True on a T4 and runs ~10–30× slower than fp16.
- **OOM:** reduce `SEQ_LEN` to 1024, or `PER_DEVICE_BATCH` is already 1.
- **Markers:** `<|thread|>`, `<|post|>`, `<|end|>` stay plain text and tokenize into a few subwords, so the embedding table is untouched and only the LoRA weights are trainable. `SPECIAL_MARKERS = True` makes them single new tokens, but then the full `embed_tokens` and `lm_head` matrices are trained too (≈7 GB extra with AdamW).
- **Adapter size:** LoRA-only, tens of MB. With `SPECIAL_MARKERS = True` add `embed_tokens`/`lm_head` (≈1.2 GB for 1.7B, ≈2.5 GB for 4B).
- **Do not** run two trainings into the same `OUTPUT_DIR` at once.
- The corpus is user-generated forum content. Use it only with the site owner's permission and follow applicable privacy/copyright law.""")

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.11",
            "mimetype": "text/x-python",
            "codemirror_mode": {"name": "ipython", "version": 3},
            "pygments_lexer": "ipython3",
            "nbconvert_exporter": "python",
            "file_extension": ".py",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = ROOT / "training" / "kaggle_qwen_cpt.ipynb"
out.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {out} ({len(cells)} cells, {out.stat().st_size} bytes)")
