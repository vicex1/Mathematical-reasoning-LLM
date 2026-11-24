import argparse
import json
from pathlib import Path

import torch

from model import CharTokenizer, MathTransformer


def sample_batch(source, block_size, batch_size, device="cpu", generator=None):
    if source.ndim != 1:
        raise ValueError("Source data must be one-dimensional")
    if len(source) <= block_size:
        raise ValueError("Source data must contain at least block_size + 1 tokens")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    starts = torch.randint(
        len(source) - block_size, (batch_size,), generator=generator
    )
    x = torch.stack([source[i:i + block_size] for i in starts])
    y = torch.stack([source[i + 1:i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval-interval", type=int, default=300)
    parser.add_argument("--eval-iters", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--n-embd", type=int, default=128)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-layer", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("checkpoints/math_transformer.pt")
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--cpu-threads", type=int)
    args = parser.parse_args()

    if args.steps < 1 or args.eval_interval < 1 or args.eval_iters < 1:
        raise SystemExit("steps, eval-interval, and eval-iters must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available")
    if args.cpu_threads is not None:
        if args.cpu_threads < 1:
            raise SystemExit("cpu-threads must be positive")
        torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)

    texts = [
        path.read_text(encoding="utf-8")
        for path in sorted(args.data_dir.glob("*.txt"))
    ]
    if not texts:
        raise SystemExit(f"Add permitted .txt training files to {args.data_dir}/")
    text = "\n".join(texts)

    tokenizer = CharTokenizer(text=text)
    ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    if len(ids) < args.block_size + 2:
        raise SystemExit("Training corpus is too small for this block size.")

    split = int(0.9 * len(ids))
    train_data, val_data = ids[:split], ids[split:]
    if len(train_data) <= args.block_size or len(val_data) <= args.block_size:
        raise SystemExit("Both training and validation splits must exceed block_size.")

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | characters: {len(ids)} | vocab: {tokenizer.vocab_size}")

    config = {
        "block_size": args.block_size,
        "n_embd": args.n_embd,
        "n_head": args.n_head,
        "n_layer": args.n_layer,
        "dropout": args.dropout,
    }
    model = MathTransformer(vocab_size=tokenizer.vocab_size, **config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    def batch(source):
        return sample_batch(
            source, args.block_size, args.batch_size, device=device
        )

    @torch.no_grad()
    def estimate():
        model.eval()
        result = {}
        for name, source in [("train", train_data), ("val", val_data)]:
            losses = []
            for _ in range(args.eval_iters):
                x, y = batch(source)
                _, loss = model(x, y)
                losses.append(loss.item())
            result[name] = sum(losses) / len(losses)
        model.train()
        return result

    model.train()
    for step in range(args.steps):
        if step % args.eval_interval == 0 or step == args.steps - 1:
            metrics = estimate()
            print(f"step {step}: train={metrics['train']:.3f}, val={metrics['val']:.3f}")
        x, y = batch(train_data)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "vocab": tokenizer.vocab(),
        "config": config,
    }, args.checkpoint)
    run_config = vars(args) | {"device": device, "model": config}
    config_path = args.checkpoint.with_suffix(".json")
    config_path.write_text(
        json.dumps(run_config, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(f"Saved {args.checkpoint}")
    print(f"Saved {config_path}")


if __name__ == "__main__":
    main()
