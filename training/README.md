# tunGPT training pipeline (Qwen + QLoRA)

This folder contains the "GPT-4chan recipe" for Tunisian Derja: **continued
pretraining** of a base Qwen model on forum threads, not instruction tuning.

```
data/threads.jsonl
        │  tools/build_lm_corpus.py   (dedupe, PII scrub, forum-66 exclusion, chunking)
        ▼
data/lm/train.jsonl, data/lm/val.jsonl
        │  training/train_cpt_qlora.py (Kaggle GPU, 4-bit QLoRA)
        ▼
out/qwen-tungpt-lora/  (adapter + tokenizer + run_config.json)
        │  training/sample.py
        ▼
generated Tunisian forum replies
```

No authors are written into the corpus and no per-post author markers are used.
Threads are rendered as:

```
<|thread|> forum=المنتدى العام title=شنوة رايكم
<|post|> post text
<|post|> reply text
<|end|>
```

---

## 1. Build the corpus (local, CPU only)

```powershell
python tools/build_lm_corpus.py --input data\threads.jsonl --out-dir data\lm
```

First do a smoke run on a slice:

```powershell
python tools/build_lm_corpus.py --limit-threads 1000 --out-dir data\lm_smoke
```

What it keeps and drops:

| Category | Decision |
| --- | --- |
| Forum 66 (`English & French discussion`) | dropped entirely |
| Posts from all other forums (Arabic, Arabizi, French, English, mixed) | kept |
| Posts with fewer than `--min-post-chars` chars or no letters | dropped |
| Announcements / stickies (title starts with إعلان, مثبت, …) | dropped |
| Threads with < 2 kept posts or < 120 kept chars | dropped |
| Long threads over `--max-posts` / `--max-thread-chars` | split into continuation chunks, no posts dropped |
| Duplicate thread copies (earlier overlapping crawler runs) | richest copy kept |
| URLs, e-mails, phone numbers, @handles | replaced with a space |
| Author names / user ids | never written |

Defaults are in `python tools/build_lm_corpus.py --help`; the useful knobs are
`--max-posts` (default 80) and `--max-thread-chars` (default 20000) for chunk
size, `--min-posts` / `--min-chars` for thread filtering, and `--val-ratio`
(default 0.01) and `--val-after` for validation. All chunks of one thread go to
the same split.

Output: `data/lm/train.jsonl`, `data/lm/val.jsonl`, `data/lm/meta.json` with
counts and an estimated token count (chars / 2.5). Split threads produce
multiple records (same `thread_id`, with `part` / `n_parts` fields). Chunks
default to at most 80 posts / 20k chars; training's `--max-thread-tokens`
defaults to 32768 so normal chunks are not truncated.

Upload `train.jsonl` (and optionally `val.jsonl`) to Kaggle as a **private
dataset**, e.g. named `tungpt-lm`. A 600 MB corpus compresses well.

---

## 2. Train on Kaggle

1. Create a notebook, add your dataset, and select **Accelerator → GPU T4 x2**
   or **P100** (single GPU is enough; the script does not use DDP).

   > **Shortcut:** `training/kaggle_qwen_cpt.ipynb` is a self-contained notebook
   > that writes `train_cpt_qlora.py` and `sample.py` itself, finds the corpus
   > under `/kaggle/input`, runs a dry run, trains, and zips the adapter. Upload
   > it via **Notebooks → Import**, add the corpus dataset, enable GPU + Internet,
   > and run all cells. You only need to upload the corpus. Regenerate it after
   > editing the training scripts with `py tools/make_kaggle_notebook.py`.
2. Install the pinned stack (Kaggle already has torch + CUDA):

   ```bash
   !pip install -q -r training/requirements-kaggle.txt
   ```

3. Upload the repo (or `git clone` it) and run:

   ```bash
   !python training/train_cpt_qlora.py \
       --model Qwen/Qwen3-4B-Base \
       --train-file /kaggle/input/tungpt-lm/train.jsonl \
       --val-file   /kaggle/input/tungpt-lm/val.jsonl \
       --output-dir /kaggle/working/qwen3-4b-tungpt-lora \
       --seq-len 2048 \
       --per-device-batch-size 1 \
       --gradient-accumulation-steps 16 \
       --learning-rate 1e-4 \
       --num-train-epochs 1
   ```

   Add `--max-train-tokens 30000000` for a quick 1–2 hour sanity run.

   On a T4 (compute capability 7.5), fused SDPA can fail with
   `CUDA error: an illegal memory access`. Add `--attn-implementation eager` to
   fall back to the math attention path (the Kaggle notebook does this by
   default).

   On Kaggle's T4 image (`torch 2.11.0+cu130`), bitsandbytes 4-bit also faults
   with the same error inside `silu`/`gate_proj`. Pass `--no-load-in-4bit` to
   train plain fp16 LoRA; 4B then needs ≈11 GB, which fits a 16 GB T4. The
   notebook defaults to this.

4. Download the output directory (the notebook uses
   `/kaggle/working/qwen3-1.7b-tungpt-lora`; the 4B command above writes
   `qwen3-4b-tungpt-lora`) — adapter plus the new-token `embed_tokens` /
   `lm_head`, roughly 1–2 GB.

### Sizing on a 16 GB GPU (T4 / P100)

| Model | 4-bit QLoRA | fp16 LoRA (`--no-load-in-4bit`) | Notes |
| --- | --- | --- | --- |
| `Qwen/Qwen3-1.7B-Base` | comfortable | comfortable (≈4 GB) | seq 2048, batch 2–4 |
| `Qwen/Qwen3-4B-Base` | tight but works | tight but works (≈11 GB) | seq 2048, batch 1, grad checkpointing |
| `Qwen/Qwen3-8B-Base` | very tight | does not fit | `--seq-len 1024`, batch 1, ~9 h for 250 M tokens |

Kaggle's current T4 image (`torch 2.11.0+cu130`) faults in bitsandbytes 4-bit,
so the notebook defaults to fp16 LoRA on 1.7B.

Kaggle caps GPU sessions at ~9 hours (12 h absolute). If a full epoch does not
fit, train on a token budget (`--max-train-tokens`) with `--max-steps`, or use
`--resume-from-checkpoint auto` in a second session (checkpoints every
`--save-steps`).

`--merge` produces a standalone float16 model but needs ~10 GB RAM for 4B; the
adapter alone is all you need for `training/sample.py`.

The `<|thread|>`, `<|post|>` and `<|end|>` markers stay plain text and tokenize
as ordinary subwords, so only the LoRA adapter is trained — that's the default.
`--special-markers` registers them as single new tokens instead, which resizes
the embeddings and trains the full `embed_tokens` + `lm_head` matrices via
`modules_to_save` (roughly 7 GB extra with AdamW; pass the same flag to
`training/sample.py`).

---

## 3. Sample replies

Adapter (recommended):

```powershell
python training/sample.py `
  --model Qwen/Qwen3-4B-Base `
  --adapter out\qwen-tungpt-lora `
  --forum "المنتدى العام" --title "سؤال" `
  --post "نحب نعرف شنوة رايكم في الموضوع هذا" `
  --num-samples 3 --temperature 0.8 --top-p 0.9
```

Merged model:

```powershell
python training/sample.py --model out\qwen-tungpt-lora-merged --post "..." --greedy
```

Interactive:

```powershell
python training/sample.py --model Qwen/Qwen3-4B-Base --adapter out\qwen-tungpt-lora --interactive
```

The prompt ends with `<|post|>` and generation stops at `<|end|>`. Use
temperature 0.7–0.9 and top-p 0.85–0.95 for forum-style variety; lower it for
more factual/coherent replies.

---

## Notes and gotchas

- **Use a base model, not an instruct model.** `*-Instruct` checkpoints are
  already SFT-tuned and work against the plain-text objective.
- Qwen is Apache-2.0; Aya models are CC-BY-NC and not suitable if you plan to
  release the result commercially.
- Pin `transformers>=4.51,<5`. Qwen3 needs 4.51+, and the 5.x RCs change the
  Trainer API and can break `TrainingArguments`.
- The corpus is auto-regressive raw text: one epoch is usually right. More
  epochs on ~250 M tokens will start memorising threads.
- The forum corpus contains personal data. The builder scrubs common patterns,
  but review a random sample (and `meta.json` counts) before publishing the
  dataset or a model.
- The site's `robots.txt` declares `Content-Signal: ai-train=no`. Only proceed
  with written permission from the site owner.
