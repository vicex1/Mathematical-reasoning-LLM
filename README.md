# MathLLM: a tiny language model that can be trained from scratch

This is a small educational starter project, not a capable general-purpose LLM.
It implements a decoder-only Transformer in PyTorch, trains it from random
initialization, and provides a Discord interface.

## Important Discord limitation

The Discord bot below does **not** collect server messages for training.
Discord's Developer Policy restricts using API-obtained message content to train
AI/ML models without Discord's express permission. The bot only responds when
mentioned or when `/ask` is used, and does not save conversations.

Train using material you have the rights and permission to use (for example,
your own exercises, public-domain material, or appropriately licensed datasets).
Do not add Discord conversations to the training corpus unless Discord has
expressly authorized that use.

## 1. Install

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

## 2. Add training text

Put plain UTF-8 text files in `data/`. The included `data/toy_math.txt` is only
a tiny demonstration corpus. It is nowhere near enough to create a useful model.

## 3. Train from random initialization

```bash
python train.py --steps 3000
```

The model and character vocabulary are saved in `checkpoints/`.

Try generating text:

```bash
python chat.py
```

A tiny model trained on a tiny corpus will produce poor and often incorrect
mathematics. Treat it as an experiment, not a calculator or proof checker.

## 4. Run the Discord interface

Create a Discord application and bot in the Discord Developer Portal.
Invite it to a server with only the permissions it needs. Set the bot token
as an environment variable:

```bash
# macOS/Linux
export DISCORD_BOT_TOKEN="your-token"

# Windows PowerShell
$env:DISCORD_BOT_TOKEN="your-token"
```

Then:

```bash
python discord_bot.py
```

The bot responds to `/ask` and direct mentions. It does not read every
message, scrape history, or retain conversations. The model is local; the
Discord bot is just an interface.

## Project layout

- `model.py` — character tokenizer and decoder-only Transformer
- `train.py` — next-character language-model training loop
- `chat.py` — local interactive generation
- `discord_bot.py` — minimal Discord interface
- `data/` — permitted training text goes here
- `checkpoints/` — generated model files

## What to improve next

1. Replace character-level tokenization with a subword tokenizer (BPE).
2. Build a much larger, legally sourced mathematical corpus.
3. Add a held-out evaluation set and measure exact-answer accuracy.
4. Add a symbolic verifier (for example SymPy) for arithmetic/algebra checks.
5. Study continual-learning methods before updating weights from new material.
6. Only add Discord-derived training data if Discord expressly authorizes it.

A model does not automatically gain reliable mathematical reasoning just by
predicting the next character. Evaluation and verification are essential.
