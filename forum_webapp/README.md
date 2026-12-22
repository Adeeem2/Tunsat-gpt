# tunGPT forum webapp

A small local web UI for the `option_b_40m_cont` checkpoint. Pick a forum from
the built-in list, type a thread title, and the model generates the **first post**
followed by the **second post** using the same iterative forum generation as
`experiments/scratch_gpt/option_b_generate.ipynb`.

## Run

From the repo root (`D:\PROJECT\tunGPT`):

```powershell
pip install -r forum_webapp\requirements.txt
python forum_webapp\app.py
```

Then open <http://127.0.0.1:5000>.

The app loads `experiments/scratch_gpt/runs/option_b_40m_cont/final_model.pt` once
at startup and reuses it for every request. No model files are copied or changed.

## Configuration

Environment variables (optional):

```powershell
$env:PORT = "5001"                                      # default 5000
$env:HOST = "127.0.0.1"                                 # default 127.0.0.1
$env:TUNGPT_DEVICE = "cpu"                              # default auto (cuda if available)
$env:TUNGPT_CHECKPOINT = "D:\path\to\final_model.pt"    # default option_b_40m_cont
```

The editable pieces are at the top of `forum_webapp/app.py`:

- `FORUMS` — the forum names shown in the dropdown (the API rejects any value not
  in this list).
- `NUM_ROUNDS = 2` — generates the first post, feeds it back into the thread, then
  generates the second post.
- `MAX_NEW_TOKENS`, `CONTEXT_LIMIT`, `TEMPERATURE`, `TOP_K`, `TOP_P` and the
  anti-repetition defaults match the notebook (`1.15` repetition penalty, `0.15`
  frequency penalty, no-repeat 3-grams, loop guard 4).

On the page, the **seed** field is optional: leave it empty to get a different
result each click, or enter a number (for example `42`) to reproduce a result. Each
generation round uses `seed + round_index`, as in the notebook.

## How it generates

The hidden prompt is built exactly like training data:

```text
<|thread|> forum=<forum> title=<title>
<|post|>
```

Then for two rounds:

1. generate tokens with stop markers `<|end|>`, `<|endoftext|>`, `<|thread|>`, `<|post|>`
2. keep only the first post text
3. append it to the thread and ask for the next post after `<|post|>`

If the model emits a thread-ending marker after the first post, the page shows
only the first post and explains why it stopped.

## Files

| File | Purpose |
|---|---|
| `app.py` | Flask server, model loading, forum list, iterative generation |
| `templates/index.html` | Page markup (RTL Arabic UI) |
| `static/style.css` | Styling |
| `static/app.js` | Form submit, result rendering, copy buttons |
| `requirements.txt` | Extra dependency (`flask`); the repo's `torch` and model code are reused |

## API

`POST /api/generate` accepts JSON:

```json
{"forum": "المنتدى العام", "title": "غلاء المعيشة في تونس", "seed": 42}
```

`seed` may be omitted or `null` for a random seed. The response contains `posts`
(list of generated posts with text and stop reason), `thread` (raw prompt plus
generated posts), `seed`, `forum`, `title` and timing information.
