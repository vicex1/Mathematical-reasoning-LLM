import threading
import time
from concurrent.futures import ThreadPoolExecutor

import discord_bot
from model import CharTokenizer, format_prompt


def test_discord_inference_is_serialized(monkeypatch):
    discord_bot.model = object()
    discord_bot.tokenizer = CharTokenizer(text=format_prompt("Q"))
    discord_bot.device = "cpu"
    active = 0
    maximum_active = 0
    counter_lock = threading.Lock()

    def fake_complete(*args, **kwargs):
        nonlocal active, maximum_active
        with counter_lock:
            active += 1
            maximum_active = max(maximum_active, active)
        time.sleep(0.02)
        with counter_lock:
            active -= 1
        return "ok"

    monkeypatch.setattr(discord_bot, "complete", fake_complete)
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(discord_bot.answer, ["Q"] * 4))

    assert results == ["ok"] * 4
    assert maximum_active == 1
