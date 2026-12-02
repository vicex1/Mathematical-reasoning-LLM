<div align="center">

# 🧮 Mathematical Reasoning LLM

**Can a small language model learn arithmetic from examples?**
<br>An educational research project that trains a character-level Transformer from scratch—and measures what it can and cannot do.

[![Tests](https://img.shields.io/github/actions/workflow/status/vicex1/Mathematical-reasoning-LLM/tests.yml?branch=main&style=for-the-badge&label=tests)](https://github.com/vicex1/Mathematical-reasoning-LLM/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white&style=for-the-badge)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white&style=for-the-badge)](https://pytorch.org/)
[![License](https://img.shields.io/github/license/vicex1/Mathematical-reasoning-LLM?style=for-the-badge)](LICENSE)

[Quick start](#quick-start) ·
[Experiments](#experiments) ·
[Exact verifier](#exact-math-verifier) ·
[Discord bot](#discord-bot) ·
[Research & results](#research--results)

</div>

---

## What is this?

A compact, from-scratch experiment in mathematical language modeling. The model is a **decoder-only Transformer** with a **character-level tokenizer**, trained to predict the next character. The repository includes data-generation tools, reproducible evaluation, learning baselines, a local chat interface, a Discord interface, and a small exact-arithmetic AST.

> **Honest scorecard:** this model has not demonstrated reliable arithmetic generalization. It is an educational research prototype—not a dependable calculator, general-purpose LLM, symbolic algebra system, or proof checker.

## ✨ Highlights

- Train a small PyTorch Transformer from random initialization.
- Generate synthetic arithmetic data and keep training, development, and final evaluation splits separate.
- Compare against lookup-table and character 5-gram learning baselines.
- Explore curriculum learning with verifier-filtered examples.
- Inspect a scoped expression AST with exact rational arithmetic and checked rewrite rules.
- Run locally in a terminal or use the optional Discord bot.

## 🚀 Quick start

Python 3.11 or newer is recommended. Create an environment and install the project dependencies:

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
```

Generate a reproducible synthetic corpus, train the model, then start a local chat:

```bash
python generate_data.py --seed 1337
python train.py --steps 3000
python chat.py
```

The generator writes JSONL training data under `data/train_json/` and held-out evaluation sets under `eval/`. Training starts from random initialization and saves checkpoints and their configurations under `checkpoints/`. The included toy corpus is only a tiny demonstration dataset; it is not enough to produce a useful model.

For GPU training, install the PyTorch build that matches your CUDA setup from [pytorch.org](https://pytorch.org/get-started/locally/). On Apple Silicon, PyTorch can use MPS when available.

## 🧪 Experiments

Run the registered format comparison:

```bash
python run_experiments.py
```

It compares plain, reversed, and scratchpad target formats across seeds, reports ID/OOD metrics with Wilson intervals, and includes lookup-table, character 5-gram, and exact-arithmetic reference baselines. Use `--device cpu` to select CPU explicitly.

Generate curriculum data and launch the multi-seed curriculum experiment:

```bash
python curriculum.py --seed 1337
python3 run_curriculum.py
```

The curriculum runner trains staged models, applies exact-verifier feedback, and evaluates on reserved ID/OOD development sets. It refuses to overwrite an existing run or generated dataset. For more options and experiment protocol, see [RESULTS.md](./RESULTS.md).

### Results, without the hype

- The registered format comparison did not produce OOD exact matches.
- A diagnostic scale sweep reached **0–0.13% exact match** on four-digit OOD arithmetic.
- The curriculum milestone did not meet its pre-registered learning-evidence criterion.
- The exact arithmetic reference is a correctness ceiling, **not** a learned-model competitor.

These are results for the tested setup—not a claim that Transformers cannot learn arithmetic. See [RESULTS.md](./RESULTS.md) for methods, confidence intervals, baselines, and limitations. The reserved `eval_final.jsonl` is intentionally excluded from normal evaluation and must remain untouched until the protocol is locked.

## ✅ Exact math verifier

The model generates answers; a separate, deterministic AST-backed verifier can check a limited subset of questions:

- Integer-valued arithmetic.
- Supported single-variable linear equations in `x`.
- Exact rational expression evaluation in the AST utilities.
- Narrow rewrite rules with explicit preconditions and rejection reasons.

Chat and Discord can return an exact AST result when the tokenizer cannot represent a supported expression. For tokenizable questions, they preserve the model response and verify its answer. Unsupported questions are not made reliable by the verifier.

The AST is deliberately scoped. Canonicalization expands sparse rational polynomials only up to degree 32 and 256 terms, then falls back to structural normalization. It is **not** a complete algebraic equivalence checker, general equation solver, or proof checker. SymPy is used only as a test oracle, never in the runtime path.

## 📚 Training data

By default, `train.py` reads JSONL records from `data/train_json/`. Each record must include `question`, `solution`, and `answer`. Plain UTF-8 `.txt` files in `data/` are opt-in with `--include-txt`; separate examples with blank lines and use the `User:` / `Assistant:` format.

Create synthetic data with:

```bash
python generate_data.py --seed 1337
```

The default generator creates 2,500 training examples per operation and 500 per operation in each evaluation split, using distinct seeds. Use `--format txt` or `--format both` to opt into text output. Evaluation data is never training input, and the final holdout is not used by the standard evaluator unless `--include-final` is explicitly passed.

**Use only data you have the rights and permission to use**—for example, your own exercises, public-domain material, or appropriately licensed datasets. PDFs are not read by the trainer; convert permitted material to the supported format first.

## 💬 Discord bot

The bot runs the model locally and responds when mentioned or when `/ask` is used. It does not save conversations or collect server messages for training.

Set a bot token in your environment, then launch the bot:

```bash
# macOS / Linux
export DISCORD_BOT_TOKEN="your-token"

# Windows PowerShell
# $env:DISCORD_BOT_TOKEN="your-token"

python discord_bot.py
```

Invite the bot with only the permissions it needs. Discord's Developer Policy restricts using API-obtained message content to train AI/ML models without Discord's express permission; do not add Discord conversations to the training corpus unless that use is expressly authorized.

## 🛠️ Tests & code quality

Install the test tools and run the same checks used by GitHub Actions:

```bash
python -m pip install pytest ruff sympy
python -m ruff check .
python -m pytest
```

The test suite includes CPU smoke training, data-leakage checks, reproducibility checks, AST tests, and SymPy differential tests. CI runs on pushes and pull requests.

## 🗺️ Project map

| File / directory | Purpose |
| --- | --- |
| `model.py` | Character tokenizer and decoder-only Transformer |
| `train.py` | Next-character training, checkpoint save/resume |
| `chat.py` | Local interactive chat |
| `discord_bot.py` | Optional Discord interface |
| `math_ast.py` | Expression AST, exact evaluation, canonical forms, checked rewrites |
| `math_solver.py` | Exact answers for the supported runtime question subset |
| `generate_data.py` | Synthetic training and evaluation data |
| `evaluate.py`, `baselines.py` | Evaluation metrics and learning baselines |
| `curriculum.py`, `verifier_feedback.py` | Curriculum generation and verifier-filtered examples |
| `tests/` | Unit, integration, and differential tests |
| `eval/` | Held-out evaluation data; keep the final holdout sealed |
| `reports/` | Technical and experiment reports |

## 🔎 Research & results

- [Experiment results and limitations](./RESULTS.md)
- [Technical research report](./reports/mathematical-reasoning-llm-technical-report.pdf)
- [Phase 1 scale-sweep handoff](./reports/phase-1-plain-format-scale-sweep-handoff.md)
- [Development plan](./Plans/Mathematical%20Reasoning%20LLM%20Development%20Plan%20%28v2%29.md)

---

<div align="center">
<sub>Built with Python, PyTorch, and a healthy respect for evaluation. 🧠</sub>
</div>
