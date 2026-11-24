import argparse
import json
from pathlib import Path
import torch
from model import CharTokenizer, MathTransformer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval-interval", type=int, default=300)
    args = parser.parse_args()

    data_dir = Path("data")
    texts = [p.read_text(encoding="utf-8") for p in data_dir.glob("*.txt")]
    if not texts:
        raise SystemExit("Add permitted .txt training files to data/")
    text = "\n".join(texts)

    tokenizer = CharTokenizer(text=text)
    ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    if len(ids) < args.block_size + 2:
        raise SystemExit("Training corpus is too small for this block size.")

    split = int(0.9 * len(ids))
    train_data, val_data = ids[:split], ids[split:]
    if len(val_data) <= args.block_size:
        val_data = train_data[-(args.block_size + 1):]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | characters: {len(ids)} | vocab: {tokenizer.vocab_size}")

    model = MathTransformer(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        n_embd=128, n_head=4, n_layer=4, dropout=0.1
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    def batch(source):
        ix = torch.randint(len(source) - args.block_size - 1, (args.batch_size,))
        x = torch.stack([source[i:i+args.block_size] for i in ix])
        y = torch.stack([source[i+1:i+args.block_size+1] for i in ix])
        return x.to(device), y.to(device)

    @torch.no_grad()
    def estimate():
        model.eval()
        result = {}
        for name, source in [("train", train_data), ("val", val_data)]:
            losses = []
            for _ in range(10):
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

    Path("checkpoints").mkdir(exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "vocab": tokenizer.vocab(),
        "config": {
            "block_size": args.block_size,
            "n_embd": 128, "n_head": 4, "n_layer": 4, "dropout": 0.1
        }
    }, "checkpoints/math_transformer.pt")
    print("Saved checkpoints/math_transformer.pt")

if __name__ == "__main__":
    main()
