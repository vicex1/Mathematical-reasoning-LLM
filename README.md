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
- Exact verification for generated answers to integer-valued arithmetic and
  supported single-variable linear equations in `x`.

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
`eval/eval_id.jsonl`, `eval/eval_ood.jsonl`, and `eval/eval_final.jsonl`.
Use `--format txt` or `--format both` for opt-in text output. The trainer loads
JSONL by default and canonical-deduplicates commutative questions. Evaluation
files are never training input. Defaults generate 2,500 training examples per
operation and 500 per operation in each evaluation split, with distinct seeds.
Keep `eval_final.jsonl` untouched until the model and evaluation protocol are
locked; use it only for final reporting. The standard evaluator never reads
this split unless explicitly requested with `--include-final`.

```bash
python evaluate.py --checkpoint checkpoints/math_transformer.pt --include-final
```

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
compares lookup-table, character 5-gram, and exact arithmetic reference
baselines, and records a training memorisation probe in
`runs/ablation/experiment_results.json`. This experiment is evidence about
this fixed setup only; consult `RESULTS.md`.
The runner uses an available accelerator by default; pass `--device cpu` to
reproduce the registered CPU run. Its `--position-encodings` option supports
the learned-absolute versus rotary comparison documented in `RESULTS.md`.

## Tests

Install the test tools, including SymPy for the AST differential tests, and run:

```bash
python -m pip install pytest ruff sympy
python -m pytest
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
- `math_ast.py` — exact expression AST, parser, evaluator, canonical form, and
  checked rewrite rules (Phase 2 scoped foundation)
- `data/` — permitted `.txt` training data
- `data/train_json/` — permitted JSONL training records
- `eval/` — held-out evaluation sets; never training data
- `checkpoints/` — generated model files
- `reports/mathematical-reasoning-llm-technical-report.pdf` — overview of
  implementation, experimental evidence, limitations, and future roadmap

## Research plan and current progress

Phase 1 engineering and measurement criteria are complete; the experiments did
not demonstrate reliable arithmetic generalization. Phase 2's scoped AST and
checked-rule acceptance criteria are complete, but this is not a general
symbolic engine or proof checker. SymPy is used only as a test oracle, never in
the runtime path. The runtime math verifier uses the AST parser and evaluator
for integer-valued arithmetic and single-variable linear equations in `x`.
Chat and Discord return an exact AST answer when the model tokenizer cannot
represent a supported expression; otherwise they retain the model response and
verify it. Results and pre-registered criteria are recorded in
[RESULTS.md](./RESULTS.md). A detailed
[plain-format scale-sweep handoff report](./reports/phase-1-plain-format-scale-sweep-handoff.md)
records the full protocol, per-seed outcomes, limitations, and planning
questions.

The AST's canonical form combines and expands sparse polynomials with rational
coefficients when degree is at most 32 and the result has at most 256 terms;
unsupported or larger expressions fall back to deterministic structural
normalization. It is not a complete algebraic equivalence checker. Rewrite
rules are narrow, named transformations with explicit preconditions and may
reject when their side conditions cannot be established. Adjacent single-letter
symbols use conventional implicit multiplication (`4ac` means `4*a*c`); use
underscore identifiers such as `x_1` for multi-character variable names. Rule
applications can receive explicit `Assumptions(nonzero={...},
nonnegative={...})`; unknown side conditions are rejected rather than guessed.

### Phase 3: curriculum prototype

The Phase 3 scaffold generates four cumulative arithmetic levels and separate
ID/OOD development splits. Existing `eval*.jsonl` questions are reserved during
generation, and the trainer checks nested evaluation directories for leakage.
The early one-digit levels default to 20 training and 10 evaluation examples
per operation because their unique question space is small; level 4 defaults
to 1,000 training and 500 examples per operation in each evaluation split.
Milestone 3.1 has run, but its learning-evidence criterion was not met.

```bash
python curriculum.py --seed 1337
python train.py \
  --train-jsonl-dir data/curriculum/level_1 \
  --eval-dir eval \
  --checkpoint checkpoints/curriculum_level_1.pt
python verifier_feedback.py \
  --checkpoint checkpoints/curriculum_level_1.pt \
  --input data/curriculum/level_2/train.jsonl \
  --output data/curriculum/feedback/level_2/verified.jsonl \
  --eval-dir eval
python train.py \
  --train-jsonl-dir data/curriculum/feedback/level_2 \
  --eval-dir eval \
  --init-checkpoint checkpoints/curriculum_level_1.pt \
  --checkpoint checkpoints/curriculum_level_2.pt
```

The feedback collector retries model attempts and retains only exact integer
answers accepted by the AST-backed verifier. It stores a canonical answer, not
the model's unverified explanation. Train the next stage from verified records
with `--init-checkpoint`; this loads model
weights and starts a fresh optimizer, unlike `--resume`. Evaluation remains
separate: for example, use
`python evaluate.py --checkpoint checkpoints/curriculum_level_2.pt --eval-dir eval/curriculum/level_2`.
The preregistered three-seed Milestone 3.1 experiment can be run with:

```bash
python3 run_curriculum.py
```

It generates seed-specific data, trains all four stages, performs verifier
feedback on levels 2–4, then evaluates only the level-4 ID/OOD sets against the
lookup and character 5-gram learning baselines. Protocol, source/data/checkpoint
hashes, acceptance counts and results are written under
`runs/curriculum/phase3_1/`. The runner refuses to overwrite an existing run
or generated dataset. It never scores the reserved final holdout. This
experiment did not meet its registered criterion and provides no evidence of
reliable arithmetic generalization; see [RESULTS.md](./RESULTS.md) for the
results and limitations.
Use `python3 run_curriculum.py --continue-missing-seeds` to continue a partial
run without replacing completed seed results; incomplete per-seed artifacts
must be archived first.

The follow-up diagnostic trains on all verifier-generated gold solutions,
rather than model-generated accepted attempts, using new development questions:

```bash
python3 run_supervised_curriculum.py
```

This is exploratory and cannot retroactively meet Phase 3.1's criterion. Its
separate protocol and results are saved under
`runs/curriculum/phase3_1_supervised/`. It improved ID accuracy but remained
below 0.5% on OOD, so it does not demonstrate generalization. The final
holdout is not scored.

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

Before any further model tuning, evaluation now reports a direct algorithmic
baseline and operand digit-length bands in addition to operation-level results.
The generator also reserves a fresh `eval_final.jsonl` reporting split; this
file must not be used for training, validation, checkpoint selection, or
hyperparameter decisions.
