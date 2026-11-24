# Mathematical-reasoning-LLM

This is a small educational project exploring a decoder-only Transformer
trained from random initialization to generate mathematical text. It uses
character-level tokenization and next-character prediction; it is not a
capable general-purpose LLM or a reliable calculator or proof checker.

## Architecture

- Framework: PyTorch
- Model: decoder-only Transformer
- Tokenizer: character-level
- Objective: next-character prediction
- Optimizer: AdamW
- Interfaces: local chat and Discord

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

## Add training text

Put plain UTF-8 text files in `data/`. The included `data/toy_math.txt` is only
a tiny demonstration corpus, nowhere near enough to create a useful model.

To create a reproducible synthetic corpus and held-out evaluation sets:

```bash
python generate_data.py --seed 1337
```

By default this writes training examples to `data/synthetic_train.txt` and
`data/train_json/synthetic_train.jsonl`, and held-out sets to
`eval/eval_id.jsonl` and `eval/eval_ood.jsonl`. Use `--format txt` or
`--format jsonl` to choose one training format. Evaluation files are kept in
`eval/` and are never training input.

## Train and chat

```bash
python train.py --steps 3000
python chat.py
```

Training starts from random initialization and saves the model and character
vocabulary in `checkpoints/`. Each run also saves its full configuration as a
JSON file beside the checkpoint. The training script does not resume from an
existing checkpoint.

## Tests

Install pytest in the project environment and run:

```bash
python -m pip install pytest
python -m pytest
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

## Limitations and roadmap

The initial model is intentionally small and is not expected to demonstrate
meaningful mathematical reasoning. A model does not automatically gain
reliable reasoning just by predicting the next character; evaluation and
verification are essential.

Possible next steps:

1. Replace character-level tokenization with a subword tokenizer such as BPE.
2. Expand the corpus with legally sourced mathematical material.
3. Add mathematical evaluation benchmarks and a held-out evaluation set.
4. Add a symbolic verifier (for example, SymPy) for algebra checks.
5. Add checkpoint resumption and study continual-learning methods.
6. Only use Discord-derived training data if Discord expressly authorizes it.
