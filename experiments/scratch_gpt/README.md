# tunGPT from-scratch decoder experiment

A separate, from-scratch training track for learning/experimenting with a decoder-only
language model on the Tunisian Derja forum corpus. It does **not** touch Plan C or
`data/lm/`.

The model, byte-level BPE, optimizer/schedules, checkpoint helpers and HDF5 loader are
taken from the cloned `train-llm-from-scratch` repo. The scripts here add:

- tunGPT JSONL -> HDF5 preparation (`prepare_data.py`: char toy and full 32k BPE);
- fp16 autocast + `GradScaler` support (T4 / GTX 1650), bf16, and fp32 fallback;
- epoch-based `train_steps` computed from the real tokenized dataset size;
- resumable `last.pt`, milestone snapshots, final model, validation metrics and samples;
- checkpoint generation with the embedded tokenizer (`generate.py`).

## Files

| File | Purpose |
|---|---|
| `prepare_data.py` | `char` toy slice or `bpe` 32k tokenizer (with chat specials) + full `train.jsonl`/`val.jsonl` -> HDF5 |
| `train.py` | Base pretraining loop (single GPU/CPU or `torchrun` DDP, fp16/bf16/fp32) |
| `configs/option_b_64m.json` | **New:** ~64.4M param chat-ready base decoder, 32k BPE, ctx 2048, 10 layers, GQA |
| `tools/build_sft_data.py` *(repo `tools/`)* | Build clean Q&A chat conversations from `data/threads.jsonl` (+ optional `--extra-chats`) |
| `prepare_sft.py` | Encode masked chat conversations into packed `tokens` + `loss_mask` HDF5 rows |
| `sft_train.py` | Prompt-masked SFT from a base checkpoint (single GPU/CPU or `torchrun` DDP) |
| `configs/option_b_64m_sft.json` | SFT run config matching the 64M architecture |
| `generate_chat.py` | Load an SFT checkpoint and answer `<|system|>/<|user|>/<|assistant|>` prompts |
| `option_b_64m_chat_kaggle.ipynb` | **New:** end-to-end Kaggle notebook (clean corpus -> BPE -> 64M base -> SFT -> chat test) |
| `generate.py` | Legacy forum-prompt generation from base checkpoints |
| `configs/char_toy.json` | ~1M param, 4-layer, ctx 512 char-level toy (2 epochs on 10 MB slice) |
| `configs/option_b_40m.json` | Legacy ~39.3M param decoder, 32k BPE, ctx 1024, 8 layers, GQA, tied embeddings |
| `prompts/*.json` | Fixed forum prompts and `option_b_chat_prompts.json` for SFT sampling/chat tests |
| `common.py` | Shared tokenizer/HDF5/generation/chat-template helpers |

Data outputs go to `experiments/scratch_gpt/data/` (not committed by default):

```
data/char_toy/{train.h5,val.h5,tokenizer.json,prep_meta.json}
data/clean_32k/{train.h5,val.h5,sft_train.h5,sft_val.h5,tokenizer.json,prep_meta.json,sft_prep_meta.json}
data/bpe32k/                  # legacy 40M data (left untouched)
```

Fresh corpus outputs go to `data/lm_clean/` (`train.jsonl`, `val.jsonl`, `meta.json`) and fresh SFT conversations to `data/sft/`; the old `data/lm/` and `data/bpe32k/` are never overwritten.

Run outputs go to `experiments/scratch_gpt/runs/<run_name>/`:

```
last.pt                    # resumable full checkpoint (weights + AdamW + GradScaler)
final_model.pt             # compact final model-only checkpoint (for generate.py)
snapshots/step_XXXXXX.pt   # periodic model-only checkpoints (last 2 kept)
samples/step_XXXXXX.txt    # prompt samples generated every sample_every steps
logs/pretrain_*.jsonl      # metrics JSONL (train_loss, lr, tok_per_s, val_loss, val_ppl)
run_config.json            # resolved settings
```

## Dependencies

Run from the tunGPT root (`D:\PROJECT\tunGPT` locally, or a writable copy on Kaggle).
The scripts add `train-llm-from-scratch` to `sys.path` automatically; you do not need
`pip install -e` it.

```bash
pip install h5py tqdm regex jaxtyping tiktoken
```

PyTorch with the right CUDA build must already be installed. On Kaggle, do **not**
reinstall torch — only the small packages above.

---

## A. Local quick run: char-level toy

This verifies the whole pipeline (data prep -> training -> sampling) in minutes on a
laptop/GPU. It uses a uniformly shuffled 10 MB slice of `data/lm_clean/train.jsonl` and a
1 MB slice of `data/lm_clean/val.jsonl` (pass `--train_jsonl` / `--val_jsonl` to use
another corpus); the toy tokenizer builds a character vocabulary from
that slice and treats `<|thread|>`, `<|post|>`, `<|end|>`, `<|endoftext|>` as single
special ids.

```powershell
cd D:\PROJECT\tunGPT

# 1. Build shuffled char toy data (~10M tokens, 40 MB HDF5)
python experiments\scratch_gpt\prepare_data.py char --workers 1

# 2. Train the ~1M-param toy (optional --amp_dtype fp16 on GTX 1650; default fp32)
python experiments\scratch_gpt\train.py --config experiments\scratch_gpt\configs\char_toy.json

# 3. Sample from the final model
python experiments\scratch_gpt\generate.py ^
  --checkpoint experiments\scratch_gpt\runs\char_toy\final_model.pt ^
  --prompt-file experiments\scratch_gpt\prompts\char_toy_prompts.json ^
  --max-new-tokens 120 --device auto
```

On a 4 GB GTX 1650 the toy fits easily. If you want faster sampling/training there,
add `--amp_dtype fp16` to `train.py`. If CUDA OOM (unlikely for the toy), add
`--batch_size 16 --grad_accum 2`.

You can watch progress in:

- console: `step X/Y | loss ... | lr ... | tok/s ... | seen ...M | scale ...`
- `experiments/scratch_gpt/runs/char_toy/logs/pretrain_*.jsonl`
- `experiments/scratch_gpt/runs/char_toy/samples/step_*.txt`

---

## B. Kaggle heavy run: 32k BPE + Option B (~39.3M params, full corpus)

### 1. Kaggle setup (notebook cells)

Use a GPU notebook with **2x T4** (or 1x T4 / P100 / L4 / A100; it also runs on one GPU).
The corpus `data/lm/train.jsonl` (~838 MB) and `val.jsonl` (~8 MB) can stay in a Kaggle
dataset; attach the repo code as a dataset or clone it, and make a writable copy under
`/kaggle/working/tunGPT`:

```python
# Cell 1: writable repo copy
# Adjust the source path to where your code repo is attached/cloned.
!mkdir -p /kaggle/working
!cp -r /kaggle/input/<your-code-dataset>/tunGPT /kaggle/working/tunGPT
%cd /kaggle/working/tunGPT

# Small dependencies only; torch is already Kaggle's CUDA build.
!pip -q install h5py tqdm regex jaxtyping tiktoken

# Locate your attached corpus (example; adjust to your dataset name)
import os, glob
print(glob.glob('/kaggle/input/*/lm/train.jsonl'))
print(glob.glob('/kaggle/input/*/lm/val.jsonl'))
```

If copying the whole local repo is awkward, it is enough to copy `experiments/` and
`train-llm-from-scratch/` into `/kaggle/working/tunGPT`; do not copy the 3.7 GB
`data/threads.jsonl`. Pass the attached corpus paths explicitly to `prepare_data.py`.

```python
# Cell 2: variables (replace with the paths printed above)
import os
TRAIN_JSONL = "/kaggle/input/<your-data-dataset>/lm/train.jsonl"
VAL_JSONL   = "/kaggle/input/<your-data-dataset>/lm/val.jsonl"
os.environ["TRAIN_JSONL"] = TRAIN_JSONL
os.environ["VAL_JSONL"] = VAL_JSONL
```

### 2. Train the 32k byte-level BPE and tokenize the **full** corpus

This is CPU-heavy (single process for tokenizer learning, 4 workers for encoding).
It samples ~100 MB of whole threads uniformly across the entire `train.jsonl` to learn
BPE merges, then encodes **all** 413,423 train threads and 3,743 val threads into HDF5.
The tokenizer is saved before full encoding starts.  This section documents the legacy
40M run; new runs use the clean corpus and chat-aware tokenizer in section D.

```python
# Cell 3: prepare data (run once; ~1-3 h CPU depending on Kaggle CPU quota)
!python experiments/scratch_gpt/prepare_data.py bpe \
  --train_jsonl "$TRAIN_JSONL" \
  --val_jsonl "$VAL_JSONL" \
  --out_dir experiments/scratch_gpt/data/bpe32k \
  --vocab_size 32768 \
  --bpe_train_mb 100 \
  --workers 4
```

Expected output: `prep_meta.json` with the real corpus token count and projected steps
for Option B. Reference expectations: ~300-360M tokens, `train.h5` ~1.3-1.5 GB.

Notes:

- The BPE trainer is pure Python. If `--bpe_train_mb 100` is too slow on the CPU
  quota, use `--bpe_train_mb 50` (still 32k vocab, still trained on randomly sampled
  threads from all forums); model training data is still the full corpus.
- Once `tokenizer.json` exists, if encoding is interrupted, rerun without retraining:
  ```python
  !python experiments/scratch_gpt/prepare_data.py bpe \
    --train_jsonl "$TRAIN_JSONL" --val_jsonl "$VAL_JSONL" \
    --out_dir experiments/scratch_gpt/data/bpe32k \
    --existing_tokenizer experiments/scratch_gpt/data/bpe32k/tokenizer.json \
    --workers 4
  ```
- Tokenizer markers: `<|endoftext|>`, `<|thread|>`, `<|post|>`, `<|end|>` are single
  special ids; each thread ends with `<|endoftext|>`. New tokenizers trained by
  `prepare_data.py` also reserve `<|system|>`, `<|user|>`, `<|assistant|>` (old
  checkpoints keep their embedded 4-special tokenizer).
- `train.h5` contains the full corpus in file order; the loader **randomly shuffles
  all windows across the whole file every epoch**, so there is no head-slice/forum bias
  (fixing the Plan C run #1 problem).
- If Kaggle session limits are tight, save `data/bpe32k/` as a Kaggle output/dataset and
  reuse it in the next session; you do not need to re-tokenize.

### 3. Optional 100-step pilot (recommended)

Checks speed, memory, fp16 loss scaling and checkpointing before committing hours.

```python
# Cell 4: short pilot (single GPU example; add torchrun for 2 GPUs if you want)
!python experiments/scratch_gpt/train.py \
  --config experiments/scratch_gpt/configs/option_b_40m.json \
  --train_steps 100 \
  --eval_steps 50 --save_every 50 --snapshot_every 50 --sample_every 50 \
  --out_dir /kaggle/working/tungpt_runs/pilot \
  --log_dir  /kaggle/working/tungpt_runs/pilot/logs
```

Check the printed `tok/s`, `loss` going down, and that:
`/kaggle/working/tungpt_runs/pilot/{last.pt,final_model.pt,snapshots/,samples/}` exist.
Resume test:

```python
!python experiments/scratch_gpt/train.py \
  --config experiments/scratch_gpt/configs/option_b_40m.json \
  --train_steps 120 \
  --out_dir /kaggle/working/tungpt_runs/pilot \
  --log_dir /kaggle/working/tungpt_runs/pilot/logs \
  --resume /kaggle/working/tungpt_runs/pilot/last.pt
```

### 4. Main training run

**2x T4 DDP (recommended on Kaggle):**

```python
# Cell 5: main run, 2 GPUs
!torchrun --standalone --nproc_per_node=2 \
  experiments/scratch_gpt/train.py \
  --config experiments/scratch_gpt/configs/option_b_40m.json
```

Or equivalently:

```python
!python -m torch.distributed.run --standalone --nproc_per_node=2 \
  experiments/scratch_gpt/train.py \
  --config experiments/scratch_gpt/configs/option_b_40m.json
```

**Single GPU (1x T4, P100, L4, A100, ...):**

```python
# Cell 5 alternative: single GPU
!python experiments/scratch_gpt/train.py \
  --config experiments/scratch_gpt/configs/option_b_40m.json
```

Defaults (edit `configs/option_b_40m.json` or override on CLI):

- Model: `arch=modern`, `vocab=32768`, `ctx=1024`, `d_model=512`, 8 blocks,
  8 heads / 2 KV heads (GQA), SwiGLU FFN 1408, RMSNorm + RoPE + QK-norm, tied
  embeddings -> **~39.3M params**.
- Optimization: AdamW β=(0.9, 0.95), wd 0.1, grad clip 1.0, cosine LR 8e-4 -> 8e-5,
  warmup 3% of resolved steps.
- Batch: per-GPU `batch_size=4 x grad_accum=8 x ctx=1024` = 32,768 tokens/step/GPU
  (65,536 tok/step on 2 GPUs).
- `epochs=2`, `train_steps=null`: steps are computed from the real token count in
  `train.h5`. On 2 GPUs steps/epoch is half of 1 GPU; resume with the **same GPU count**
  (or set an explicit `--train_steps N` if you need to switch).
- Checkpoints: every 500 steps (`last.pt` resumable, model-only snapshot every 1000,
  last 2 snapshots kept), validation every 500 steps, samples every 500 steps.
  Final outputs: `experiments/scratch_gpt/runs/option_b_40m/final_model.pt` and
  `last.pt`.

For an A100 / Ampere+ GPU, bf16 is faster than fp16:

```python
!python experiments/scratch_gpt/train.py \
  --config experiments/scratch_gpt/configs/option_b_40m.json \
  --amp_dtype bf16 \
  --out_dir /kaggle/working/tungpt_runs/option_b_bf16 \
  --log_dir /kaggle/working/tungpt_runs/option_b_bf16/logs
```

If you hit OOM on a 16 GB T4 (should not happen with batch 4), halve the micro-batch
and double accumulation:

```python
--batch_size 2 --grad_accum 16 --gradient_checkpointing true
```

### 5. Resume after timeout / interruption

`last.pt` stores model weights, optimizer, GradScaler and the last completed step.
The data loader skips already-consumed batches, so it continues the shuffled stream.
Keep the same `--out_dir` and same `--config` and the same number of GPUs:

```python
!torchrun --standalone --nproc_per_node=2 \
  experiments/scratch_gpt/train.py \
  --config experiments/scratch_gpt/configs/option_b_40m.json \
  --resume experiments/scratch_gpt/runs/option_b_40m/last.pt
```

On Kaggle, `last.pt` is the full resumable checkpoint (~0.4-0.5 GB because of AdamW
moments). Download it / save it as a Kaggle output before the session ends; `final_model.pt`
is the smaller model-only checkpoint once training is finished. `final_model.pt` and
snapshots can be used for generation, but use `last.pt` for resume.

### 6. Sample / evaluate a checkpoint

```python
# Cell 6: generate from the final model (or any snapshots/step_XXXXXX.pt)
!python experiments/scratch_gpt/generate.py \
  --checkpoint experiments/scratch_gpt/runs/option_b_40m/final_model.pt \
  --prompt-file experiments/scratch_gpt/prompts/option_b_prompts.json \
  --max-new-tokens 150 --num-samples 2 \
  --temperature 0.8 --top-k 50 --top-p 0.95
```

Anti-repetition decoding is enabled by default in `common.generate_continuation` (used by
`generate.py`, the notebook and `train.py` samples):

- `repetition_penalty=1.15` — divide logits of already-generated tokens (Keskar et al.);
- `frequency_penalty=0.15`, `presence_penalty=0.0` — count-based penalties on generated tokens;
- `no_repeat_ngram_size=3` — ban tokens that would complete a 3-gram already present in the
  prompt + generated sequence;
- `loop_guard=True` (`loop_guard_repeats=4`) — detect a repeated token block at the tail
  (e.g. `ليبيا و ليبيا و ليبيا ...`), trim it to one copy and stop;
- `stop_markers=("<|end|>", "<|endoftext|>", "<|thread|>")` — stop generation at the end of
  the thread instead of drifting into a new invented thread.

CLI knobs: `--repetition-penalty`, `--frequency-penalty`, `--presence-penalty`,
`--no-repeat-ngram-size`, `--no-loop-guard`, `--loop-guard-repeats`,
`--include-prompt-in-penalties`.  To reproduce the old raw decoding (repetition loops
included), pass `--repetition-penalty 1.0 --frequency-penalty 0 --no-repeat-ngram-size 0
--no-loop-guard`.  When toggling penalties in training configs use `sample_repetition_penalty`,
`sample_frequency_penalty`, `sample_presence_penalty`, `sample_no_repeat_ngram_size`,
`sample_loop_guard`, `sample_loop_guard_repeats`.

In the notebook, the settings cell exposes `REPETITION_PENALTY`, `FREQUENCY_PENALTY`,
`PRESENCE_PENALTY`, `NO_REPEAT_NGRAM_SIZE`, `LOOP_GUARD`, `LOOP_GUARD_REPEATS` and
`STOP_MARKERS`.

Inspect validation metrics (JSONL, one dict per line):

```python
import glob, json
for path in sorted(glob.glob("/kaggle/working/tunGPT/experiments/scratch_gpt/runs/option_b_40m/logs/pretrain_*.jsonl")):
    rows = [json.loads(x) for x in open(path)]
    evals = [r for r in rows if "val_loss" in r]
    print(path, "eval points:", len(evals))
    for r in evals[-5:]:
        print(r["step"] + 1, "val_loss", round(r["val_loss"], 4), "val_ppl", round(r["val_ppl"], 1))
```

For a quick sanity check of the expected parameter count on any machine (no GPU needed):

```bash
python train-llm-from-scratch/scripts/model_report.py --config train-llm-from-scratch/configs/pretrain.json
# Or simply start train.py: it prints "Model parameters: ..." before training.
```

---

## C. Continue pretraining Option B (from `last.pt`)

`last.pt` stores the model, optimizer and GradScaler after step 8,488 on 2 GPUs.  For an
exact continuation, resume on the **same 2-GPU setup** with the same batch layout:

```bash
torchrun --standalone --nproc_per_node=2 \
  experiments/scratch_gpt/train.py \
  --config experiments/scratch_gpt/configs/option_b_40m_cont.json \
  --resume experiments/scratch_gpt/runs/option_b_40m/last.pt \
  --reset_schedule
```

`option_b_40m_cont.json` targets 4 epochs total (= 2 more epochs, 8,488 extra steps on
2 GPUs) with a fresh cosine cycle `3e-4 -> 8e-5` and a short warmup over the remaining
steps (`--reset_schedule`).  Without `--reset_schedule` the schedule is evaluated from
step 0, so the LR would start around `1.95e-4` (no fresh warmup) instead of restarting
the cycle.  Outputs go to `runs/option_b_40m_cont/`, leaving the original run untouched.

On Kaggle, override the data paths to where the dataset is mounted, e.g.:

```bash
--train_path /kaggle/input/<dataset>/train.h5 \
--val_path   /kaggle/input/<dataset>/val.h5 \
--tokenizer_path /kaggle/input/<dataset>/tokenizer.json
```

If you only have 1 GPU (or change `batch_size`/`grad_accum`/GPU count), don't resume the
2-GPU optimizer/step state — load the weights only and start a fresh phase-2 schedule/data
stream:

```bash
python experiments/scratch_gpt/train.py \
  --config experiments/scratch_gpt/configs/option_b_40m_cont.json \
  --resume experiments/scratch_gpt/runs/option_b_40m/last.pt \
  --resume_weights_only --epochs 2 --seed 2027 \
  --batch_size 2 --grad_accum 16
```

`--resume_weights_only` ignores the checkpoint's step/optimizer/GradScaler and starts
from step 0 with a new optimizer and schedule.  On a 4 GB GTX 1650 this is slow; 2×T4 on
Kaggle is recommended for full epochs.

---

## D. 64M chat/SFT pipeline (recommended new run)

This is the fresh model path. The old 40M checkpoint and `data/lm/` / `data/bpe32k/`
remain untouched and loadable; new checkpoints embed a tokenizer that additionally
reserves the chat special tokens.

### 1. Clean fresh pretraining corpus -> `data/lm_clean/`

```bash
python tools/build_lm_corpus.py --input data/threads.jsonl --out-dir data/lm_clean
```

Defaults now produce a clean corpus (all configurable; see `meta.json` for counts):

- keeps `--min-posts 2`, `--min-chars 200`, raises `--min-post-chars 25`; drops
  oversized posts (`--max-post-chars 6000`);
- drops forum 66 (English & French discussion) and announcement/sticky threads;
- strips quote blocks, `[quote]`/`[ame]`/`[img]`/BBCode/HTML, `>` quote lines,
  `:smilie:` codes, URLs, e-mails, phone numbers and `@handles`;
- drops thank-you/ack/smiley-only boilerplate posts and corrupt/emoji-only noise;
- dedupes repeated posts both inside a thread and across the whole corpus;
- keeps threads whose Arabic-letter share is `>= 0.20` (`--min-arabic-ratio`), which
  retains mixed Arabic/Derja/French/English posts while filtering Latin-only threads.
  Pass `--min-arabic-ratio 0` to keep every script;
- splits long threads into chunks (`thread_id#part`) without dropping posts;
- writes a hash-based fresh validation split (`--val-ratio 0.01`, all parts of a
  thread stay in one split).

### 2. Build fresh chat/SFT conversations -> `data/sft/`

```bash
python tools/build_sft_data.py --input data/threads.jsonl --out-dir data/sft
```

`tools/build_sft_data.py` reuses the same cleaners. For question-like threads
(`--require-question` is on by default) it turns `title + first post` into the user
message and picks one substantial useful reply (preferring reactions / earlier
replies) as the assistant message. `--no-require-question` keeps all threads.
Add manually written or synthetic chats with:

```bash
--extra-chats data/sft/curated_chats.jsonl
```

where each JSONL line is `{"messages": [{"role": "system|user|assistant",
"content": "..."}]}` or `{"prompt": "...", "response": "..."}`.

### 3. Fresh 32k BPE with chat specials + HDF5

```bash
# train the fresh tokenizer on the clean corpus and encode data/lm_clean -> data/clean_32k
python experiments/scratch_gpt/prepare_data.py bpe --workers 4
```

The fresh tokenizer reserves the forum markers **and** `<|system|>`,
`<|user|>`, `<|assistant|>` as single ids (32,505 merges + 256 byte tokens + 7
specials = 32,768 ids). Default paths are `data/lm_clean/{train,val}.jsonl` ->
`experiments/scratch_gpt/data/clean_32k/{train.h5,val.h5,tokenizer.json}`.
For the legacy 40M data pass `--train_jsonl data/lm/train.jsonl --val_jsonl
data/lm/val.jsonl --out_dir experiments/scratch_gpt/data/bpe32k` explicitly.

### 4. Pretrain the 64M base model

```bash
# single GPU
python experiments/scratch_gpt/train.py --config experiments/scratch_gpt/configs/option_b_64m.json

# Kaggle 2x T4
torchrun --standalone --nproc_per_node=2 \
  experiments/scratch_gpt/train.py --config experiments/scratch_gpt/configs/option_b_64m.json
```

`configs/option_b_64m.json`: `arch=modern`, `vocab=32768`, `context_length=2048`,
`n_embed=640`, `n_blocks=10`, `n_head=8`, `n_kv_head=2` (GQA), SwiGLU
`ffn_hidden=1728`, QK-norm, RoPE, tied embeddings -> **64,404,160 params (~64.4M)**.
Default schedule: AdamW, cosine `6e-4 -> 1e-5`, 3% warmup, `batch_size=2`,
`grad_accum=8` (2 GPUs -> 65,536 tokens/step), `epochs=3`. Outputs go to
`experiments/scratch_gpt/runs/option_b_64m/` (`last.pt`, `final_model.pt`,
snapshots, samples, logs). Resume with `--resume .../last.pt` on the same GPU count.

### 5. Prepare + run prompt-masked SFT

Chat template used by SFT and generation:

```text
<|system|>{system}<|end|><|user|>{question}<|end|><|assistant|>{answer}<|end|>
```

`encode_chat` in `common.py` sets `loss_mask=1` only on assistant content tokens
and the assistant's closing `<|end|>`; system/user tokens, role headers and user turn
ends are masked out.

```bash
# 1) tokenize + pack data/sft -> sft_train.h5 / sft_val.h5 (rows = context_length 2048)
python experiments/scratch_gpt/prepare_sft.py

# 2) fine-tune the 64M base checkpoint (lr 1e-4 -> 1e-5, 3 epochs, assistant-only loss)
# single GPU
python experiments/scratch_gpt/sft_train.py --config experiments/scratch_gpt/configs/option_b_64m_sft.json

# Kaggle 2x T4
torchrun --standalone --nproc_per_node=2 \
  experiments/scratch_gpt/sft_train.py --config experiments/scratch_gpt/configs/option_b_64m_sft.json
```

`sft_train.py` loads the base weights from `pretrained_ckpt` (default
`runs/option_b_64m/final_model.pt`) with a fresh optimizer/schedule; use
`--resume .../runs/option_b_64m_sft/last.pt` for an interrupted SFT run, or
`--init_from /path/to/base.pt` to override the base checkpoint. Outputs go to
`runs/option_b_64m_sft/` (`last.pt`, `final_model.pt`, snapshots, chat samples, logs).
Any config field can be overridden after `--config` (e.g. `--lr 5e-5 --epochs 2`,
or `--prompt_file null` to skip periodic chat samples).

### 6. Chat locally / on Kaggle

```bash
python experiments/scratch_gpt/generate_chat.py \
  --checkpoint experiments/scratch_gpt/runs/option_b_64m_sft/final_model.pt \
  --question "شنوة أحسن طريقة باش نحافظ على بطارية الهاتف؟" \
  --max-new-tokens 256 --temperature 0.6
```

`generate_chat.py` uses the embedded tokenizer and chat template, stops at
`<|end|>`/`<|user|>`/`<|system|>` and keeps anti-repetition decoding on by default
(rep penalty 1.15, freq penalty 0.15, no-repeat 3-grams, loop guard 4). Multiple
questions: repeat `--question` or pass `--prompt-file` (JSON list or chat JSONL).
Pass `--system ""` to omit the default Tunisian assistant system prompt.

### 7. Kaggle notebook

`experiments/scratch_gpt/option_b_64m_chat_kaggle.ipynb` runs the whole path in one
notebook: locate/copy repo code, build clean corpus + SFT data (or reuse attached
ones), train the 32k BPE and HDF5s, optional 64M pilot, 2xT4 base training with
auto-resume support, SFT preparation/training, an interactive chat test cell and a
cell that zips the final checkpoints. Attach the raw `threads.jsonl` dataset (or
prebuilt `lm_clean`/`sft` folders) and a code dataset/clone of this repo.

---

## Config overrides

`train.py` accepts any field from the config file after `--config`, as `--field value`.
Examples:

```bash
--lr 5e-4
--batch_size 2 --grad_accum 16
--epochs 3
--train_steps 20000
--warmup_steps 400
--amp_dtype bf16
--amp_dtype none
--out_dir /kaggle/working/my_run
--resume /kaggle/working/my_run/last.pt
--device cpu
--sample_repetition_penalty 1.2
--sample_frequency_penalty 0.2
--sample_no_repeat_ngram_size 3
--sample_loop_guard true
```

Unknown field names fail immediately. Paths inside config files are resolved relative
to the current directory first, then to the tunGPT root (`<parent of experiments>/`).

## Troubleshooting

| Symptom | Fix |
|---|---|
| `train_path not found` | Run `prepare_data.py` first, or pass `--train_path ... --val_path ... --tokenizer_path ...` |
| `ModuleNotFoundError: h5py / regex / jaxtyping / tiktoken` | `pip install h5py tqdm regex jaxtyping tiktoken` (do not reinstall torch) |
| `vocab_size ... but tokenizer has ...` | For BPE use `vocab_size: 32768`; for char keep `vocab_size: null` (auto-read from `tokenizer.json`) |
| `CUDA out of memory` | `--batch_size 2 --grad_accum 16`, optionally `--gradient_checkpointing true`; on 4 GB local GPU use batch 1 |
| T4 training slow / weird loss with bf16 | Config already uses `amp_dtype: fp16` on T4; do not force bf16 on T4 |
| BPE prep too slow | `--bpe_train_mb 50` for tokenizer learning, or rerun encoding with `--existing_tokenizer .../tokenizer.json --workers 4` |
| Windows multiprocessing error during BPE prep | Use `--workers 1` (slower, still works); Kaggle Linux supports 4 workers |
| `torchrun: command not found` | `python -m torch.distributed.run --standalone --nproc_per_node=2 ...` |
| Resume says `Nothing to train` | Checkpoint already reached `train_steps`; raise `--train_steps` or resume a different checkpoint |
| Need to switch 1 GPU <-> 2 GPUs | Use the same GPU count when resuming, or fix `--train_steps` explicitly and expect a schedule/step-count change |
| Output loops a word/phrase (`ليبيا و ليبيا ...`) | Keep anti-repetition decoding on (defaults), or raise `--repetition-penalty` / lower `--temperature`; note that prompts must end at `<|post|>` with **no trailing space** |
| Output drifts into a new thread | Stop markers are on by default; make sure custom callers pass `stop_markers` |

## Notes on the corpus and tokenizer

- Training corpus: **all** of `data/lm/train.jsonl` (413,423 threads, 838,419,080
  chars, all 145 forums); validation is the untouched `data/lm/val.jsonl` (3,743
  threads, ~8M chars).
- Own tokenizer: byte-level BPE trained from scratch with the repo's `BPETokenizer`
  on a uniformly shuffled ~100 MB sample of whole threads; vocabulary 32,768 including
  specials; every thread is encoded with the markers as special ids and ends with
  `<|endoftext|>`.
- No RL / post-training is needed for this experiment: next-token cross-entropy
  pretraining is the whole objective.
