import chat
from model import CharTokenizer, format_prompt


def test_chat_uses_ast_when_question_has_untrained_characters(monkeypatch, capsys):
    tokenizer = CharTokenizer(text=format_prompt("What is 2 + 2?"))
    monkeypatch.setattr(chat, "load", lambda: (object(), tokenizer, "cpu"))
    prompts = iter(("What is 2^5?", "/quit"))
    monkeypatch.setattr("builtins.input", lambda _: next(prompts))

    chat.main()

    assert "Math solver: exact AST answer: 32" in capsys.readouterr().out
