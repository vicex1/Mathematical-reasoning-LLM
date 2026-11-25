import argparse
import json
import math
import random
import re
import time
from pathlib import Path

import torch

from data_format import render
from model import CharTokenizer, MathTransformer, default_device


QUESTION_PATTERN = re.compile(r"User: (.*?)\nAssistant:", re.DOTALL)
REQUIRED_FIELDS = {"question", "solution", "answer"}


def _read_jsonl_records(path, required_fields):
    records = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise SystemExit(
                    f"{path}:{line_number}: invalid JSON: {error.msg}"
                ) from error
            if not isinstance(record, dict):
                raise SystemExit(
                    f"{path}:{line_number}: expected a JSON object"
                )
            missing = required_fields - record.keys()
            if missing:
                fields = ", ".join(sorted(missing))
                raise SystemExit(
                    f"{path}:{line_number}: missing required field(s): {fields}"
                )
            records.append(record)
    return records


def load_training_sources(data_dir, train_jsonl_dir, include_toy=False):
    data_dir = Path(data_dir)
    train_jsonl_dir = Path(train_jsonl_dir)
    txt_paths = sorted(data_dir.glob("*.txt"))
    jsonl_paths = sorted(train_jsonl_dir.glob("*.jsonl"))

    for path in txt_paths + jsonl_paths:
        if path.name.lower().startswith("eval"):
            raise SystemExit(f"Refusing evaluation file as training data: {path}")

    sources = []
    for path in txt_paths:
        if path.name == "toy_math.txt" and not include_toy:
            continue
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        if "\n\n" in text:
            examples = re.split(r"\n\s*\n", text)
        else:
            examples = [line for line in text.splitlines() if line.strip()]
        records = []
        for example in examples:
            match = QUESTION_PATTERN.search(example)
            records.append((example, match.group(1) if match else None))
        sources.append((path, records))

    for path in jsonl_paths:
        records = [
            (render(record), record["question"])
            for record in _read_jsonl_records(path, REQUIRED_FIELDS)
        ]
        if records:
            sources.append((path, records))

    if not any(records for _, records in sources):
        raise SystemExit(
            f"Add permitted .txt or .jsonl training files to {data_dir}/ "
            f"or {train_jsonl_dir}/"
        )
    return sources


def check_eval_leaks(sources, eval_dir):
    training_questions = {
        question
        for _, records in sources
        for _, question in records
        if question is not None
    }
    eval_dir = Path(eval_dir)
    for path in sorted(eval_dir.glob("eval*.jsonl")):
        for line_number, record in enumerate(
            _read_jsonl_records(path, {"question"}), start=1
        ):
            if record["question"] in training_questions:
                raise SystemExit(
                    f"Training question from {path}:{line_number} also appears "
                    "in evaluation data"
                )


def split_records(sources, seed=1337, validation_fraction=0.1):
    assignments = {}
    train_records = []
    val_records = []

    for source_index, (path, records) in enumerate(sources):
        keys = []
        for record_index, (_, question) in enumerate(records):
            key = (
                ("question", question)
                if question is not None
                else ("record", str(path), record_index)
            )
            keys.append(key)

        unique_keys = list(dict.fromkeys(keys))
        target_count = (
            max(1, round(validation_fraction * len(unique_keys)))
            if len(unique_keys) > 1
            else 0
        )
        already_validation = sum(
            assignments[key] for key in unique_keys if key in assignments
        )
        new_keys = [key for key in unique_keys if key not in assignments]
        selected_count = min(
            len(new_keys), max(0, target_count - already_validation)
        )
        selected = set(
            random.Random(seed + source_index).sample(new_keys, selected_count)
        )
        for key in new_keys:
            assignments[key] = key in selected

        for key, record in zip(keys, records):
            (val_records if assignments[key] else train_records).append(record)

    return train_records, val_records


def encode_masked_records(records, tokenizer):
    pieces = []
    loss_mask = []
    for index, (text, _) in enumerate(records):
        if index:
            pieces.append("\n\n")
            loss_mask.extend((False, False))
        pieces.append(text)
        mask = [False] * len(text)
        assistant_marker = "\nAssistant:"
        marker_index = text.find(assistant_marker)
        if marker_index >= 0:
            first_response_char = marker_index + len(assistant_marker)
            mask[first_response_char:] = [True] * (
                len(text) - first_response_char
            )
        loss_mask.extend(mask)
    text = "".join(pieces)
    return (
        torch.tensor(tokenizer.encode(text), dtype=torch.long),
        torch.tensor(loss_mask, dtype=torch.bool),
    )


def scheduled_learning_rate(step, total_steps, base_lr, warmup_steps):
    warmup_steps = min(warmup_steps, max(1, total_steps // 10))
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, (step - warmup_steps + 1) / decay_steps)
    return base_lr * 0.5 * (1 + math.cos(math.pi * progress))


def sample_batch(
    source,
    block_size,
    batch_size,
    device="cpu",
    generator=None,
    loss_mask=None,
):
    if source.ndim != 1:
        raise ValueError("Source data must be one-dimensional")
    if len(source) <= block_size:
        raise ValueError("Source data must contain at least block_size + 1 tokens")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    if loss_mask is None:
        starts = torch.randint(
            len(source) - block_size, (batch_size,), generator=generator
        )
    else:
        if loss_mask.ndim != 1 or len(loss_mask) != len(source):
            raise ValueError("Loss mask must match the one-dimensional source")
        eligible = loss_mask[1:].unfold(0, block_size, 1).any(dim=1).nonzero()
        if eligible.numel() == 0:
            raise ValueError("Source has no assistant targets in any batch window")
        starts = eligible[
            torch.randint(len(eligible), (batch_size,), generator=generator)
        ].flatten()
    x = torch.stack([source[i:i + block_size] for i in starts])
    y = torch.stack([source[i + 1:i + block_size + 1] for i in starts])
    batch = (x.to(device), y.to(device))
    if loss_mask is None:
        return batch
    target_mask = torch.stack([
        loss_mask[i + 1:i + block_size + 1] for i in starts
    ])
    return (*batch, target_mask.to(device))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval-interval", type=int, default=300)
    parser.add_argument("--eval-iters", type=int, default=50)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--n-embd", type=int, default=128)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-layer", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--train-jsonl-dir", type=Path, default=Path("data/train_json"))
    parser.add_argument("--include-toy", action="store_true")
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("checkpoints/math_transformer.pt")
    )
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), default="auto"
    )
    parser.add_argument("--cpu-threads", type=int)
    args = parser.parse_args()

    if (
        args.steps < 1
        or args.eval_interval < 1
        or args.eval_iters < 1
        or args.log_interval < 1
        or args.warmup_steps < 1
    ):
        raise SystemExit(
            "steps, eval-interval, eval-iters, log-interval, "
            "and warmup-steps must be positive"
        )
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS was requested but is not available")
    if args.cpu_threads is not None:
        if args.cpu_threads < 1:
            raise SystemExit("cpu-threads must be positive")
        torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)

    sources = load_training_sources(
        args.data_dir, args.train_jsonl_dir, include_toy=args.include_toy
    )
    check_eval_leaks(sources, Path("eval"))
    train_records, val_records = split_records(sources, seed=args.seed)
    train_text = "\n\n".join(text for text, _ in train_records)
    val_text = "\n\n".join(text for text, _ in val_records)
    if not train_text or not val_text:
        raise SystemExit("Training and validation splits must both contain records.")

    tokenizer = CharTokenizer(text=train_text + "\n\n" + val_text)
    train_data, train_loss_mask = encode_masked_records(train_records, tokenizer)
    val_data, val_loss_mask = encode_masked_records(val_records, tokenizer)
    if len(train_data) < args.block_size + 1 or len(val_data) < args.block_size + 1:
        raise SystemExit("Training corpus is too small for this block size.")

    if len(train_data) <= args.block_size or len(val_data) <= args.block_size:
        raise SystemExit("Both training and validation splits must exceed block_size.")

    device = args.device
    if device == "auto":
        device = default_device()
    print(
        f"Device: {device} | characters: {len(train_data) + len(val_data)} "
        f"| vocab: {tokenizer.vocab_size}"
    )

    config = {
        "block_size": args.block_size,
        "n_embd": args.n_embd,
        "n_head": args.n_head,
        "n_layer": args.n_layer,
        "dropout": args.dropout,
    }
    model = MathTransformer(vocab_size=tokenizer.vocab_size, **config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    def batch(source, loss_mask):
        return sample_batch(
            source,
            args.block_size,
            args.batch_size,
            device=device,
            loss_mask=loss_mask,
        )

    @torch.no_grad()
    def estimate():
        model.eval()
        result = {}
        for name, source, loss_mask in [
            ("train", train_data, train_loss_mask),
            ("val", val_data, val_loss_mask),
        ]:
            losses = []
            for _ in range(args.eval_iters):
                x, y, mask = batch(source, loss_mask)
                _, loss = model(x, y, loss_mask=mask)
                losses.append(loss.item())
            result[name] = sum(losses) / len(losses)
        model.train()
        return result

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    best_step = None
    training_started = time.monotonic()
    model.train()
    for step in range(args.steps):
        learning_rate = scheduled_learning_rate(
            step, args.steps, args.lr, args.warmup_steps
        )
        for param_group in optimizer.param_groups:
            param_group["lr"] = learning_rate
        if step % args.eval_interval == 0 or step == args.steps - 1:
            print(f"Evaluating at step {step}/{args.steps}", flush=True)
            metrics = estimate()
            print(
                f"step {step}: train={metrics['train']:.3f}, "
                f"val={metrics['val']:.3f}, lr={learning_rate:.6g}"
            )
            if metrics["val"] < best_val_loss:
                best_val_loss = metrics["val"]
                best_step = step
                torch.save({
                    "model": model.state_dict(),
                    "vocab": tokenizer.vocab(),
                    "config": config,
                    "best_validation_loss": best_val_loss,
                    "best_step": best_step,
                }, args.checkpoint)
        x, y, mask = batch(train_data, train_loss_mask)
        _, loss = model(x, y, loss_mask=mask)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if (step + 1) % args.log_interval == 0 or step == args.steps - 1:
            elapsed = time.monotonic() - training_started
            print(
                f"Progress: {step + 1}/{args.steps} steps "
                f"({elapsed:.1f}s elapsed)",
                flush=True,
            )

    run_config = vars(args) | {
        "device": device,
        "model": config,
        "best_validation_loss": best_val_loss,
        "best_step": best_step,
    }
    config_path = args.checkpoint.with_suffix(".json")
    config_path.write_text(
        json.dumps(run_config, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(f"Saved {args.checkpoint}")
    print(f"Saved {config_path}")


if __name__ == "__main__":
    main()
