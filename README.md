# Mathematical-reasoning-LLM
# MathLLM

**An experimental language model designed to learn mathematics from scratch.**

MathLLM is an experimental, decoder-only Transformer built in PyTorch, exploring the foundations of language modelling and the possibility of progressively acquiring mathematical knowledge.

Unlike pretrained language models, MathLLM starts with randomly initialized weights and learns patterns through next-token prediction.

## Features

- Decoder-only Transformer architecture
- Training from random initialization
- Character-level tokenization
- Next-token prediction
- PyTorch training pipeline
- Local text generation
- Discord integration

## Getting Started

```bash
git clone https://github.com/yourusername/mathllm.git
cd mathllm
pip install -r requirements.txt
```

Train the model:

```bash
python train.py --steps 3000
```

Chat with the trained model:

```bash
python chat.py
```

## Architecture

- **Framework:** PyTorch
- **Architecture:** Decoder-only Transformer
- **Tokenizer:** Character-level
- **Objective:** Next-token prediction
- **Optimizer:** AdamW

## Disclaimer

MathLLM is an early-stage experiment. The initial model is intentionally small and is not expected to demonstrate meaningful mathematical reasoning. Its purpose is to serve as a foundation for experimentation with language modelling and mathematical learning.

## Roadmap

- [ ] Implement a BPE tokenizer
- [ ] Expand the training corpus
- [ ] Mathematical evaluation benchmarks
- [ ] Checkpoint resumption
- [ ] Continual learning experiments
- [ ] Improved Discord integration

---

*An experiment in whether mathematical competence can emerge through progressive training.*
