import math
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F

EOS = "\x04"


class CharTokenizer:
    """A deliberately simple character tokenizer for a first experiment."""
    def __init__(self, text=None, vocab=None):
        if vocab is None:
            chars = sorted(set(text or ""))
            self.stoi = {ch: i for i, ch in enumerate(chars)}
        else:
            self.stoi = {ch: i for i, ch in enumerate(vocab)}
        self.itos = {i: ch for ch, i in self.stoi.items()}

    @property
    def vocab_size(self):
        return len(self.stoi)

    def encode(self, text):
        unknown = [ch for ch in text if ch not in self.stoi]
        if unknown:
            raise ValueError(f"Character not in vocabulary: {unknown[0]!r}")
        return [self.stoi[ch] for ch in text]

    def decode(self, ids):
        return "".join(self.itos[int(i)] for i in ids)

    def vocab(self):
        return [ch for ch, _ in sorted(self.stoi.items(), key=lambda x: x[1])]


def format_prompt(question):
    return f"User: {question}\nAssistant:"


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_checkpoint(path, device=None):
    if device is None:
        device = default_device()
    checkpoint = torch.load(
        Path(path), map_location=device, weights_only=True
    )
    tokenizer = CharTokenizer(vocab=checkpoint["vocab"])
    model = MathTransformer(tokenizer.vocab_size, **checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, tokenizer, device


@torch.no_grad()
def complete(model, tok, device, prompt, max_new_tokens=300, temperature=0.0):
    prompt_ids = tok.encode(prompt)
    if not prompt_ids:
        raise ValueError("Prompt must contain at least one token")

    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    eos_id = tok.stoi.get(EOS)
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -model.block_size:]
            logits, _ = model(idx_cond)
            next_logits = logits[:, -1, :]
            if temperature > 0:
                next_id = torch.multinomial(
                    F.softmax(next_logits / temperature, dim=-1), num_samples=1
                )
            else:
                next_id = torch.argmax(next_logits, dim=-1, keepdim=True)
            idx = torch.cat((idx, next_id), dim=1)
            if eos_id is not None and next_id.item() == eos_id:
                break
    finally:
        model.train(was_training)

    return tok.decode(idx[0, len(prompt_ids):].tolist()).removesuffix(EOS)


class Head(nn.Module):
    def __init__(self, n_embd, head_size, block_size, dropout):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer(
            "tril", torch.tril(torch.ones(block_size, block_size))
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        weights = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)
        weights = weights.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        weights = self.dropout(F.softmax(weights, dim=-1))
        return weights @ self.value(x)


class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        head_size = n_embd // n_head
        self.heads = nn.ModuleList([
            Head(n_embd, head_size, block_size, dropout)
            for _ in range(n_head)
        ])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.proj(torch.cat([h(x) for h in self.heads], dim=-1)))


class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.sa = MultiHeadAttention(n_embd, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffwd = FeedForward(n_embd, dropout)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class MathTransformer(nn.Module):
    def __init__(self, vocab_size, block_size=128, n_embd=128,
                 n_head=4, n_layer=4, dropout=0.1):
        super().__init__()
        if n_embd % n_head:
            raise ValueError("n_embd must be divisible by n_head")
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[
            Block(n_embd, n_head, block_size, dropout)
            for _ in range(n_layer)
        ])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, loss_mask=None):
        B, T = idx.shape
        if T > self.block_size:
            raise ValueError("Input exceeds block_size")
        positions = torch.arange(T, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)
        x = self.blocks(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            losses = F.cross_entropy(
                logits.view(B * T, C),
                targets.view(B * T),
                reduction="none",
            )
            if loss_mask is None:
                loss = losses.mean()
            else:
                if loss_mask.shape != targets.shape:
                    raise ValueError("Loss mask must have the same shape as targets")
                flat_mask = loss_mask.reshape(-1).to(dtype=losses.dtype)
                mask_count = flat_mask.sum()
                if mask_count.item() == 0:
                    raise ValueError("Loss mask must include at least one target")
                loss = (losses * flat_mask).sum() / mask_count
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=300, temperature=0.8, top_k=40):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < values[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
        return idx
