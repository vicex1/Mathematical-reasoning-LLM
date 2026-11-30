from pathlib import Path

from math_solver import calculate_expected_answer, verify_math_answer
from model import complete, format_prompt, load_checkpoint

def load():
    path = Path("checkpoints/math_transformer.pt")
    if not path.exists():
        raise SystemExit("Train first: python train.py")
    return load_checkpoint(path)

def main():
    model, tok, device = load()
    print("Tiny MathLLM. Type /quit to exit.")
    while True:
        prompt = input("\nYou: ")
        if prompt.strip() == "/quit":
            break
        question = prompt.strip()
        unknown = sorted(set(ch for ch in question if ch not in tok.stoi))
        if unknown:
            exact_answer = calculate_expected_answer(question)
            if exact_answer is not None:
                print(f"Math solver: exact AST answer: {exact_answer}")
            else:
                print(
                    "Model: unsupported character(s): "
                    + ", ".join(repr(ch) for ch in unknown)
                )
            continue
        prompt = format_prompt(question)
        generated_answer = complete(
            model, tok, device, prompt, max_new_tokens=250, temperature=0.0
        )
        print("Model:" + generated_answer)
        verification = verify_math_answer(question, generated_answer)
        if verification is not None:
            print(f"Math solver: {verification}")

if __name__ == "__main__":
    main()
