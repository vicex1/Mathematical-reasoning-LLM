# Mathematical-reasoning-LLM

This is a small educational project exploring a decoder-only Transformer
trained from random initialization to generate mathematical text. It uses
character-level tokenization and next-character prediction; it is not a
capable general-purpose LLM or a reliable calculator or proof checker.

**Project report:** [Mathematical Reasoning LLM: A Technical Research Report](./reports/mathematical-reasoning-llm-technical-report.pdf)

## Architecture

- Framework: PyTorch
- Model: decoder-only Transformer
- Tokenizer: character-level
- Objective: next-character prediction
- Optimizer: AdamW
- Interfaces: local chat and Discord
- Exact verification for generated answers to integer arithmetic and simple
  equations of the form `x + n = m` or `x - n = m`.

The experimental model generates the answer first. The verifier then checks
its final integer answer for supported questions without evaluating
user-provided code. Unsupported questions still use the model without
verification; this does not make it a general-purpose solver or proof checker.

## Important Discord limitation

The Discord bot does **not** collect server messages for training. Discord's
Developer Policy restricts using API-obtained message content to train AI/ML
models without Discord's express permission. The bot only responds when
mentioned or when `/ask` is used, and does not save conversations.

Train using material you have the rights and permission to use (for example,
your own exercises, public-domain material, or appropriately licensed
datasets). Do not add Discord conversations to the training corpus unless
Discord has expressly authorized that use.

## Install

Python 3.11+ is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

For GPU training, install the PyTorch build appropriate for your CUDA version
from https://pytorch.org/get-started/locally/.

## Add training data

The trainer reads JSONL records by default. Put them in
`data/train_json/`; each record must contain `question`, `solution`, and
`answer`. Plain UTF-8 `.txt` files in `data/` are opt-in with
`--include-txt`; separate examples with blank lines and use the `User:` /
`Assistant:` format. The included `data/toy_math.txt` is only a tiny
demonstration corpus, nowhere near enough to create a useful model.

PDFs are not read by `train.py`. Convert material to the supported JSONL or
text format before training, and only use content you have permission to
reproduce and use for model training.

To create a reproducible synthetic corpus and held-out evaluation sets:

```bash
python generate_data.py --seed 1337
```

By default this writes JSONL training examples to
`data/train_json/synthetic_train.jsonl`, and held-out sets to
`eval/eval_id.jsonl` and `eval/eval_ood.jsonl`. Use `--format txt` or
`--format both` for opt-in text output. The trainer loads JSONL by default and
canonical-deduplicates commutative questions. Evaluation files are kept in
`eval/` and are never training input. Defaults generate 2,500 training
examples per operation and 500 per operation in each evaluation split; training,
ID evaluation and OOD evaluation use distinct seeds.

## Train and chat

```bash
python train.py --steps 3000
python chat.py
```

Training starts from random initialization and saves the model and character
vocabulary in `checkpoints/`. Each run also saves its full configuration as a
JSON file beside the checkpoint. Use `--resume` to continue a matching saved
checkpoint, including optimizer and RNG state.
Training batches contain complete padded examples and mask padding targets.
The resume-compatible schedule warms up and then holds the configured learning
rate constant.

The training target format can be selected with `--data-format plain`,
`--data-format reversed`, or `--data-format scratchpad`. The latter two formats
are experimental encodings, not established improvements.

To run the pre-registered three-format, three-seed comparison:

```bash
python run_experiments.py
```

This trains each configuration, reports ID/OOD metrics with Wilson intervals,
compares lookup-table and character 5-gram baselines, and records a training
memorisation probe in `runs/ablation/experiment_results.json`. This experiment
is evidence about this fixed setup only; consult `RESULTS.md`.
The runner uses an available accelerator by default; pass `--device cpu` to
reproduce the registered CPU run. Its `--position-encodings` option supports
the learned-absolute versus rotary comparison documented in `RESULTS.md`.

## Tests

Install pytest in the project environment and run:

```bash
python -m pip install pytest
python -m pytest
python -m pip install ruff
python -m ruff check .
```

The CPU smoke test runs 50 training steps on a small generated corpus. The same
test suite runs in GitHub Actions.

## Run the Discord interface

Create a Discord application and bot in the Discord Developer Portal. Invite
it to a server with only the permissions it needs, then set the bot token as
an environment variable:

```bash
# macOS/Linux
export DISCORD_BOT_TOKEN="your-token"

# Windows PowerShell
$env:DISCORD_BOT_TOKEN="your-token"
```

Run the bot:

```bash
python discord_bot.py
```

The model runs locally; the Discord bot is only an interface. It does not read
every message, scrape history, or retain conversations.

## Project layout

- `model.py` — character tokenizer and decoder-only Transformer
- `train.py` — next-character language-model training loop
- `chat.py` — local interactive generation
- `discord_bot.py` — minimal Discord interface
- `data/` — permitted `.txt` training data
- `data/train_json/` — permitted JSONL training records
- `eval/` — held-out evaluation sets; never training data
- `checkpoints/` — generated model files
- `reports/mathematical-reasoning-llm-technical-report.pdf` — overview of
  implementation, experimental evidence, limitations, and future roadmap

## Research plan and current progress

Work is limited to Phase 1 of the development plan. Later AST, symbolic-engine,
and proof-checker work has **not** started. Results and the pre-registered
criteria are recorded in [RESULTS.md](./RESULTS.md). A detailed
[plain-format scale-sweep handoff report](./reports/phase-1-plain-format-scale-sweep-handoff.md)
records the full protocol, per-seed outcomes, limitations, and planning
questions.

### Phase 1: reliable, measurable baseline

- **Milestone 1.1 — pipeline:** Complete. Training uses example-aligned,
  padded batches and masks padding targets; resume equivalence, same-seed CPU
  reproducibility, and padding behavior have tests; canonical deduplication
  and evaluation-leak checks are active; inference input handling and Discord
  worker locking are covered.
- **Milestone 1.2 — measurement:** Complete for the current 10,000-example
  setup. The ID and OOD splits each contain 2,000 examples (500 per operation);
  evaluation reports Wilson intervals, and the runner includes three seeds,
  lookup and character 5-gram baselines, and a training memorisation probe.
- **Milestone 1.3 — format ablation:** The initial registered run was null and
  invalid for format comparison because it selected a checkpoint before the
  final training step. That checkpoint-selection bug is fixed and the rerun is
  complete. Exact-match accuracy remains near zero, no format met the
  preregistered criterion, and no format winner is claimed.
  The plan's secondary learned-absolute versus rotary positional-encoding
  comparison is also complete; it did not meet its preregistered improvement
  criterion, and no positional-encoding winner is claimed.
- **Diagnostic scale sweep — complete:** Plain format only, 3k/10k/30k steps,
  embedding sizes 128/256, and seeds 11/23/37 (18 runs). Training used Apple
  MPS and final evaluation used CPU. ID exact-match accuracy reached about
  43–45% at 30k steps, but four-digit OOD accuracy remained at or below 0.13%.
  See `RESULTS.md` for confidence intervals, baselines, and limitations; these
  results do not demonstrate reliable arithmetic generalisation.

The small model's results do not demonstrate mathematical reasoning or
reliable arithmetic generalisation. Further architecture work is deferred
until the baseline measurements are complete and reviewed.
