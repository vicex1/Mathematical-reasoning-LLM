from pathlib import Path
import torch
from model import CharTokenizer, MathTransformer

def load():
    path = Path("checkpoints/math_transformer.pt")
    if not path.exists():
        raise SystemExit("Train first: python train.py")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(path, map_location=device, weights_only=False)
    tok = CharTokenizer(vocab=ckpt["vocab"])
    model = MathTransformer(tok.vocab_size, **ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, tok, device

def main():
    model, tok, device = load()
    print("Tiny MathLLM. Type /quit to exit.")
    while True:
        prompt = input("\nYou: ")
        if prompt.strip() == "/quit":
            break
        prompt = "\nUser: " + prompt + "\nAssistant:"
        # Unknown characters are omitted in this minimal demo.
        prompt = "".join(ch for ch in prompt if ch in tok.stoi)
        if not prompt:
            print("Model: I cannot represent that input with this tiny vocabulary.")
            continue
        x = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
        out = model.generate(x, max_new_tokens=250, temperature=0.7)
        generated = tok.decode(out[0].tolist())
        print("Model:" + generated[len(prompt):])

if __name__ == "__main__":
    main()
