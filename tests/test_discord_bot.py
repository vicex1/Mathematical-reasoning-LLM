import threading
import time
from concurrent.futures import ThreadPoolExecutor

import discord_bot
import pytest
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


def test_discord_generates_then_verifies_answer(monkeypatch):
    question = "What is 2 + 2?"
    generated_answer = "Add the two numbers. Answer: 5"
    discord_bot.model = object()
    discord_bot.tokenizer = CharTokenizer(
        text=format_prompt(question) + generated_answer
    )
    discord_bot.device = "cpu"
    monkeypatch.setattr(
        discord_bot, "complete", lambda *args, **kwargs: generated_answer
    )

    result = discord_bot.answer(question)

    assert result == (
        "Add the two numbers. Answer: 5\n"
        "Math solver: Incorrect: model answered 5; correct answer is 4."
    )


def test_discord_uses_exact_ast_when_question_has_untrained_characters(monkeypatch):
    discord_bot.model = object()
    discord_bot.tokenizer = CharTokenizer(text=format_prompt("What is 2 + 2?"))
    discord_bot.device = "cpu"
    monkeypatch.setattr(
        discord_bot,
        "complete",
        lambda *args, **kwargs: pytest.fail("Model should not receive '^'"),
    )

    assert discord_bot.answer("What is 2^5?") == (
        "Answer: 32\nMath solver: exact AST result."
    )
