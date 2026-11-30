import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path

import torch

from data_format import canonical_question, render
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


def load_training_sources(
    data_dir,
    train_jsonl_dir,
    include_toy=False,
    include_txt=False,
    data_format="plain",
):
    data_dir = Path(data_dir)
    train_jsonl_dir = Path(train_jsonl_dir)
    txt_paths = sorted(
        path for path in data_dir.glob("*.txt")
        if not path.name.startswith("._")
    )
    jsonl_paths = sorted(
        path for path in train_jsonl_dir.glob("*.jsonl")
        if not path.name.startswith("._")
    )

    for path in txt_paths + jsonl_paths:
        if path.name.lower().startswith("eval"):
            raise SystemExit(f"Refusing evaluation file as training data: {path}")

    sources = []
    seen_questions = set()
    for path in txt_paths if include_txt else []:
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
            question = match.group(1) if match else None
            key = canonical_question(question)
            if key is not None and key in seen_questions:
                continue
            if key is not None:
                seen_questions.add(key)
            records.append((example, question))
        if records:
            sources.append((path, records))

    for path in jsonl_paths:
        records = []
        for record in _read_jsonl_records(path, REQUIRED_FIELDS):
            key = canonical_question(record["question"])
            if key in seen_questions:
                continue
            seen_questions.add(key)
            records.append((render(record, data_format), record["question"]))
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
        canonical_question(question)
        for _, records in sources
        for _, question in records
        if question is not None
    }
    eval_dir = Path(eval_dir)
    for path in sorted(eval_dir.rglob("eval*.jsonl")):
        for line_number, record in enumerate(
            _read_jsonl_records(path, {"question"}), start=1
        ):
            if canonical_question(record["question"]) in training_questions:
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


def encode_examples(records, tokenizer):
    examples = []
    for text, _ in records:
        ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)
        assistant_marker = "\nAssistant:"
        marker_index = text.find(assistant_marker)
        mask = torch.zeros(len(text), dtype=torch.bool)
        if marker_index >= 0:
            first_response_char = marker_index + len(assistant_marker)
            mask[first_response_char:] = True
        examples.append((ids, mask))
    return examples


def sample_aligned_batch(examples, block_size, batch_size, device="cpu", generator=None):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    for ids, mask in examples:
        if len(ids) > block_size:
            raise ValueError(
                f"Example length {len(ids)} exceeds block_size {block_size}; "
                "increase block_size"
            )
    indices = torch.randint(
        len(examples), (batch_size,), generator=generator
    )
    xs, ys, masks = [], [], []
    for index in indices:
        ids, mask = examples[index.item()]
        padding = block_size - len(ids)
        x = torch.cat((ids, torch.zeros(padding, dtype=torch.long)))
        y = torch.cat((ids[1:], torch.zeros(padding + 1, dtype=torch.long)))
        target_mask = torch.cat((
            mask[1:],
            torch.zeros(padding + 1, dtype=torch.bool),
        ))
        xs.append(x)
        ys.append(y)
        masks.append(target_mask)
    return (
        torch.stack(xs).to(device),
        torch.stack(ys).to(device),
        torch.stack(masks).to(device),
    )


def scheduled_learning_rate(step, total_steps, base_lr, warmup_steps):
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    return base_lr


def _normalize_checkpoint_identity(identity):
    normalized = identity.copy()
    model_config = normalized["model_config"].copy()
    model_config.setdefault("position_encoding", "learned_absolute")
    normalized["model_config"] = model_config
    return normalized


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
    parser.add_argument("--checkpoint-interval", type=int, default=1)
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
    parser.add_argument(
        "--position-encoding",
        choices=("learned_absolute", "rotary"),
        default="learned_absolute",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--train-jsonl-dir", type=Path, default=Path("data/train_json"))
    parser.add_argument("--eval-dir", type=Path, default=Path("eval"))
    parser.add_argument("--include-toy", action="store_true")
    parser.add_argument("--include-txt", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        help=(
            "Initialize a new curriculum stage from model weights without "
            "resuming optimizer state"
        ),
    )
    parser.add_argument(
        "--data-format", choices=("plain", "reversed", "scratchpad"), default="plain"
    )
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
        or args.checkpoint_interval < 1
    ):
        raise SystemExit(
            "steps, eval-interval, eval-iters, log-interval, "
            "warmup-steps, and checkpoint-interval must be positive"
        )
    if args.resume and args.init_checkpoint:
        raise SystemExit("--resume and --init-checkpoint cannot be used together")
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
        args.data_dir,
        args.train_jsonl_dir,
        include_toy=args.include_toy,
        include_txt=args.include_txt,
        data_format=args.data_format,
    )
    check_eval_leaks(sources, args.eval_dir)
    train_records, val_records = split_records(sources, seed=args.seed)
    train_text = "\n\n".join(text for text, _ in train_records)
    val_text = "\n\n".join(text for text, _ in val_records)
    if not train_text or not val_text:
        raise SystemExit("Training and validation splits must both contain records.")
    data_fingerprint = hashlib.sha256(
        (train_text + "\n--VALIDATION--\n" + val_text).encode("utf-8")
    ).hexdigest()

    init_payload = None
    initial_checkpoint_info = None
    if args.init_checkpoint is not None:
        if not args.init_checkpoint.is_file():
            raise SystemExit(
                f"Initialization checkpoint not found: {args.init_checkpoint}"
            )
        init_payload = torch.load(
            args.init_checkpoint, map_location="cpu", weights_only=True
        )
        initial_checkpoint_info = {
            "path": str(args.init_checkpoint),
            "sha256": hashlib.sha256(args.init_checkpoint.read_bytes()).hexdigest(),
        }

    shared_format_vocabulary = (
        "Column work: ones tens hundreds thousands ten-thousands "
        "write carry borrow final Answer (reversed): 0123456789"
    )
    if init_payload is None:
        tokenizer = CharTokenizer(
            text=train_text + "\n\n" + val_text + shared_format_vocabulary
        )
    else:
        tokenizer = CharTokenizer(vocab=init_payload["vocab"])
        unknown = sorted(
            set(train_text + "\n\n" + val_text + shared_format_vocabulary)
            - tokenizer.stoi.keys()
        )
        if unknown:
            raise SystemExit(
                "Curriculum data contains characters absent from the "
                f"initialization checkpoint vocabulary: {unknown!r}"
            )
    train_examples = encode_examples(train_records, tokenizer)
    val_examples = encode_examples(val_records, tokenizer)
    longest_example = max(
        len(ids) for ids, _ in train_examples + val_examples
    )
    if longest_example > args.block_size:
        raise SystemExit(
            f"Longest example is {longest_example} characters, "
            f"but block_size is {args.block_size}"
        )

    device = args.device
    if device == "auto":
        device = default_device()
    print(
        f"Device: {device} | examples: {len(train_examples) + len(val_examples)} "
        f"| vocab: {tokenizer.vocab_size}"
    )

    config = {
        "block_size": args.block_size,
        "n_embd": args.n_embd,
        "n_head": args.n_head,
        "n_layer": args.n_layer,
        "dropout": args.dropout,
        "position_encoding": args.position_encoding,
    }
    if init_payload is not None and init_payload["config"] != config:
        raise SystemExit(
            "Initialization checkpoint model configuration does not match"
        )
    model = MathTransformer(vocab_size=tokenizer.vocab_size, **config).to(device)
    if init_payload is not None:
        model.load_state_dict(init_payload["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    start_step = 0
    best_val_loss = float("inf")
    best_step = None
    checkpoint_payload = None
    loss_curve = []
    if args.resume:
        if not args.checkpoint.exists():
            raise SystemExit(f"Resume checkpoint not found: {args.checkpoint}")
        saved = torch.load(
            args.checkpoint, map_location="cpu", weights_only=False
        )
        state = saved.get("training_state")
        if state is None:
            raise SystemExit("Checkpoint has no resumable training state")
        expected = {
            "model_config": config,
            "data_fingerprint": data_fingerprint,
            "seed": args.seed,
            "learning_rate": args.lr,
            "batch_size": args.batch_size,
            "warmup_steps": args.warmup_steps,
            "eval_interval": args.eval_interval,
            "eval_iters": args.eval_iters,
            "data_format": args.data_format,
            "device": device,
        }
        if _normalize_checkpoint_identity(state["identity"]) != expected:
            raise SystemExit("Resume configuration or training data does not match")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = state["next_step"]
        best_val_loss = saved["best_validation_loss"]
        best_step = saved["best_step"]
        loss_curve = list(state.get("loss_curve", []))
        torch.set_rng_state(state["rng_state"])
        if torch.cuda.is_available() and state["cuda_rng_state"] is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng_state"])
        random.setstate(state["python_rng_state"])
        checkpoint_payload = saved
        initial_checkpoint_info = saved.get("initial_checkpoint")
    identity = {
        "model_config": config,
        "data_fingerprint": data_fingerprint,
        "seed": args.seed,
        "learning_rate": args.lr,
        "batch_size": args.batch_size,
        "warmup_steps": args.warmup_steps,
        "eval_interval": args.eval_interval,
        "eval_iters": args.eval_iters,
        "data_format": args.data_format,
        "device": device,
    }

    def batch(source, loss_mask):
        return sample_aligned_batch(
            source,
            args.block_size,
            args.batch_size,
            device=device,
        )

    @torch.no_grad()
    def estimate():
        model.eval()
        result = {}
        for name, source, loss_mask in [
            ("train", train_examples, None),
            ("val", val_examples, None),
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
    training_started = time.monotonic()
    model.train()
    for step in range(start_step, args.steps):
        learning_rate = scheduled_learning_rate(
            step, args.steps, args.lr, args.warmup_steps
        )
        for param_group in optimizer.param_groups:
            param_group["lr"] = learning_rate
        if step % args.eval_interval == 0:
            print(f"Evaluating at step {step}/{args.steps}", flush=True)
            metrics = estimate()
            if not loss_curve or loss_curve[-1]["step"] != step:
                loss_curve.append({"step": step, **metrics})
            print(
                f"step {step}: train={metrics['train']:.3f}, "
                f"val={metrics['val']:.3f}, lr={learning_rate:.6g}"
            )
            if metrics["val"] < best_val_loss:
                best_val_loss = metrics["val"]
                best_step = step
                checkpoint_payload = {
                    "model": {
                        key: value.detach().clone()
                        for key, value in model.state_dict().items()
                    },
                    "vocab": tokenizer.vocab(),
                    "config": config,
                    "best_validation_loss": best_val_loss,
                    "best_step": best_step,
                }
                if initial_checkpoint_info is not None:
                    checkpoint_payload["initial_checkpoint"] = (
                        initial_checkpoint_info
                    )
        x, y, mask = batch(train_examples, None)
        _, loss = model(x, y, loss_mask=mask)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        checkpoint_payload["training_state"] = {
            "identity": identity,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "next_step": step + 1,
            "rng_state": torch.get_rng_state(),
            "cuda_rng_state": (
                torch.cuda.get_rng_state_all()
                if torch.cuda.is_available()
                else None
            ),
            "python_rng_state": random.getstate(),
            "last_loss": loss.detach().cpu(),
            "loss_curve": list(loss_curve),
        }
        if (
            (step + 1) % args.checkpoint_interval == 0
            or step == args.steps - 1
        ):
            torch.save(checkpoint_payload, args.checkpoint)
        if (step + 1) % args.log_interval == 0 or step == args.steps - 1:
            elapsed = time.monotonic() - training_started
            print(
                f"Progress: {step + 1}/{args.steps} steps "
                f"({elapsed:.1f}s elapsed)",
                flush=True,
            )

    if not loss_curve or loss_curve[-1]["step"] != args.steps:
        final_metrics = estimate()
        loss_curve.append({"step": args.steps, **final_metrics})
        if final_metrics["val"] < best_val_loss:
            best_val_loss = final_metrics["val"]
            best_step = args.steps
            checkpoint_payload.update({
                "model": {
                    key: value.detach().clone()
                    for key, value in model.state_dict().items()
                },
                "best_validation_loss": best_val_loss,
                "best_step": best_step,
            })
        checkpoint_payload["training_state"]["loss_curve"] = list(loss_curve)
        torch.save(checkpoint_payload, args.checkpoint)

    run_config = vars(args) | {
        "device": device,
        "model": config,
        "initial_checkpoint_sha256": (
            initial_checkpoint_info["sha256"]
            if initial_checkpoint_info is not None
            else None
        ),
        "best_validation_loss": best_val_loss,
        "best_step": best_step,
        "loss_curve": loss_curve,
    }
    config_path = args.checkpoint.with_suffix(".json")
    config_path.write_text(
        json.dumps(run_config, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(f"Saved {args.checkpoint}")
    print(f"Saved {config_path}")


if __name__ == "__main__":
    main()
