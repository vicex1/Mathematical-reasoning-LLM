from pathlib import Path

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
        prompt = format_prompt(prompt)
        # Unknown characters are omitted in this minimal demo.
        prompt = "".join(ch for ch in prompt if ch in tok.stoi)
        if not prompt:
            print("Model: I cannot represent that input with this tiny vocabulary.")
            continue
        print("Model:" + complete(
            model, tok, device, prompt, max_new_tokens=250, temperature=0.7
        ))

if __name__ == "__main__":
    main()
