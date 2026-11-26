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
    return complete_batch(
        model, tok, device, [prompt], max_new_tokens, temperature
    )[0]


@torch.no_grad()
def complete_batch(
    model,
    tok,
    device,
    prompts,
    max_new_tokens=300,
    temperature=0.0,
):
    if not prompts:
        return []
    encoded = [tok.encode(prompt) for prompt in prompts]
    if any(not ids for ids in encoded):
        raise ValueError("Prompts must contain at least one token")
    lengths = {len(ids) for ids in encoded}
    if len(lengths) != 1:
        raise ValueError("Batched prompts must have equal lengths")
    prompt_length = lengths.pop()
    idx = torch.tensor(encoded, dtype=torch.long, device=device)
    eos_id = tok.stoi.get(EOS)
    if eos_id is None:
        raise ValueError("Tokenizer vocabulary must contain EOS")
    finished = torch.zeros(len(prompts), dtype=torch.bool, device=device)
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
            next_id[finished] = eos_id
            idx = torch.cat((idx, next_id), dim=1)
            finished |= next_id[:, 0] == eos_id
            if finished.all():
                break
    finally:
        model.train(was_training)

    outputs = []
    for row in idx[:, prompt_length:].tolist():
        if eos_id in row:
            row = row[:row.index(eos_id)]
        outputs.append(tok.decode(row))
    return outputs


class Head(nn.Module):
    def __init__(
        self, n_embd, head_size, block_size, dropout,
        position_encoding="learned_absolute",
    ):
        super().__init__()
        if position_encoding not in {"learned_absolute", "rotary"}:
            raise ValueError(f"Unknown position encoding: {position_encoding}")
        if position_encoding == "rotary" and head_size % 2:
            raise ValueError("Rotary position encoding requires an even head size")
        self.position_encoding = position_encoding
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        if position_encoding == "rotary":
            inverse_frequency = 1.0 / (
                10000 ** (
                    torch.arange(0, head_size, 2, dtype=torch.float32)
                    / head_size
                )
            )
            self.register_buffer(
                "rotary_inverse_frequency", inverse_frequency, persistent=False
            )
        self.register_buffer(
            "tril", torch.tril(torch.ones(block_size, block_size))
        )
        self.dropout = nn.Dropout(dropout)

    def _apply_rotary_embedding(self, tensor):
        batch, sequence, width = tensor.shape
        paired = tensor.reshape(batch, sequence, width // 2, 2)
        positions = torch.arange(
            sequence,
            device=tensor.device,
            dtype=self.rotary_inverse_frequency.dtype,
        )
        angles = torch.outer(positions, self.rotary_inverse_frequency)
        cosine = angles.cos().to(dtype=tensor.dtype).unsqueeze(0)
        sine = angles.sin().to(dtype=tensor.dtype).unsqueeze(0)
        first, second = paired.unbind(dim=-1)
        rotated = torch.stack(
            (first * cosine - second * sine, first * sine + second * cosine),
            dim=-1,
        )
        return rotated.flatten(start_dim=-2)

    def forward(self, x):
        _, T, _ = x.shape
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)
        if self.position_encoding == "rotary":
            q = self._apply_rotary_embedding(q)
            k = self._apply_rotary_embedding(k)
        return F.scaled_dot_product_attention(
            q.unsqueeze(1),
            k.unsqueeze(1),
            v.unsqueeze(1),
            attn_mask=self.tril[:T, :T].bool(),
            dropout_p=self.dropout.p if self.training else 0.0,
        ).squeeze(1)


class MultiHeadAttention(nn.Module):
    def __init__(
        self, n_embd, n_head, block_size, dropout,
        position_encoding="learned_absolute",
    ):
        super().__init__()
        head_size = n_embd // n_head
        self.heads = nn.ModuleList([
            Head(
                n_embd, head_size, block_size, dropout, position_encoding
            )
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
    def __init__(
        self, n_embd, n_head, block_size, dropout,
        position_encoding="learned_absolute",
    ):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.sa = MultiHeadAttention(
            n_embd, n_head, block_size, dropout, position_encoding
        )
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffwd = FeedForward(n_embd, dropout)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class MathTransformer(nn.Module):
    def __init__(self, vocab_size, block_size=128, n_embd=128,
                 n_head=4, n_layer=4, dropout=0.1,
                 position_encoding="learned_absolute"):
        super().__init__()
        if n_embd % n_head:
            raise ValueError("n_embd must be divisible by n_head")
        if position_encoding not in {"learned_absolute", "rotary"}:
            raise ValueError(f"Unknown position encoding: {position_encoding}")
        head_size = n_embd // n_head
        if position_encoding == "rotary" and head_size % 2:
            raise ValueError("Rotary position encoding requires an even head size")
        self.block_size = block_size
        self.position_encoding = position_encoding
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = (
            nn.Embedding(block_size, n_embd)
            if position_encoding == "learned_absolute"
            else None
        )
        self.blocks = nn.Sequential(*[
            Block(n_embd, n_head, block_size, dropout, position_encoding)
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
        x = self.token_embedding(idx)
        if self.position_embedding is not None:
            positions = torch.arange(T, device=idx.device)
            x = x + self.position_embedding(positions)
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
