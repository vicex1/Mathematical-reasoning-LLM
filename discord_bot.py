import os
from pathlib import Path
import discord
from discord import app_commands
import torch
from model import CharTokenizer, MathTransformer

CHECKPOINT = Path("checkpoints/math_transformer.pt")
TOKEN = os.getenv("DISCORD_BOT_TOKEN")

def load_model():
    if not CHECKPOINT.exists():
        raise RuntimeError("Train the model first with: python train.py")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    tokenizer = CharTokenizer(vocab=ckpt["vocab"])
    model = MathTransformer(tokenizer.vocab_size, **ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, tokenizer, device

model = tokenizer = device = None

def answer(prompt):
    prompt = "\nUser: " + prompt + "\nAssistant:"
    prompt = "".join(ch for ch in prompt if ch in tokenizer.stoi)
    if not prompt:
        return "My current vocabulary cannot represent that message yet."
    ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    with torch.no_grad():
        result = model.generate(ids, max_new_tokens=220, temperature=0.7)
    return tokenizer.decode(result[0].tolist())[len(prompt):].strip() or "(no output)"

class MathBot(discord.Client):
    def __init__(self):
        intents = discord.Intents.default()
        super().__init__(intents=intents)
        self.tree = app_commands.CommandTree(self)

    async def setup_hook(self):
        await self.tree.sync()

client = MathBot()

@client.event
async def on_ready():
    print(f"Logged in as {client.user}")

@client.tree.command(name="ask", description="Ask the experimental mathematics model")
@app_commands.describe(question="A mathematical question")
async def ask(interaction: discord.Interaction, question: str):
    await interaction.response.defer(thinking=True)
    # Deliberately no conversation logging or training-data collection.
    response = answer(question)
    await interaction.followup.send(response[:1900])

@client.event
async def on_message(message):
    if message.author.bot or client.user not in message.mentions:
        return
    prompt = message.content.replace(f"<@{client.user.id}>", "").strip()
    prompt = prompt.replace(f"<@!{client.user.id}>", "").strip()
    if not prompt:
        return
    await message.reply(answer(prompt)[:1900], mention_author=False)

if __name__ == "__main__":
    if not TOKEN:
        raise SystemExit("Set DISCORD_BOT_TOKEN in your environment.")
    model, tokenizer, device = load_model()
    client.run(TOKEN)
