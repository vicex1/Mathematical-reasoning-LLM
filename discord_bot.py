import asyncio
import os
from pathlib import Path
import threading

import discord
from discord import app_commands

from math_solver import calculate_expected_answer, verify_math_answer
from model import complete, format_prompt, load_checkpoint

CHECKPOINT = Path("checkpoints/math_transformer.pt")
TOKEN = os.getenv("DISCORD_BOT_TOKEN")

def load_model():
    if not CHECKPOINT.exists():
        raise RuntimeError("Train the model first with: python train.py")
    return load_checkpoint(CHECKPOINT)

model = tokenizer = device = None
_inference_lock = threading.Lock()

def answer(prompt):
    question = prompt
    unknown = sorted(set(ch for ch in question if ch not in tokenizer.stoi))
    if unknown:
        exact_answer = calculate_expected_answer(question)
        if exact_answer is not None:
            return f"Answer: {exact_answer}\nMath solver: exact AST result."
        return "Unsupported character(s): " + ", ".join(repr(ch) for ch in unknown)
    prompt = format_prompt(question)
    with _inference_lock:
        generated_answer = complete(
            model, tokenizer, device, prompt, max_new_tokens=220, temperature=0.0
        ).strip() or "(no output)"
    verification = verify_math_answer(question, generated_answer)
    if verification is not None:
        return f"{generated_answer}\nMath solver: {verification}"
    return generated_answer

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

@client.tree.command(name="ask", description="Ask the math assistant")
@app_commands.describe(question="A mathematical question")
async def ask(interaction: discord.Interaction, question: str):
    await interaction.response.defer(thinking=True)
    # Deliberately no conversation logging or training-data collection.
    response = await asyncio.to_thread(answer, question)
    await interaction.followup.send(response[:1900])

@client.event
async def on_message(message):
    if message.author.bot or client.user not in message.mentions:
        return
    prompt = message.content.replace(f"<@{client.user.id}>", "").strip()
    prompt = prompt.replace(f"<@!{client.user.id}>", "").strip()
    if not prompt:
        return
    response = await asyncio.to_thread(answer, prompt)
    await message.reply(response[:1900], mention_author=False)

if __name__ == "__main__":
    if not TOKEN:
        raise SystemExit("Set DISCORD_BOT_TOKEN in your environment.")
    model, tokenizer, device = load_model()
    client.run(TOKEN)
