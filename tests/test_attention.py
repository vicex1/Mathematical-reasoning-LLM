import torch
from torch.nn import functional as F

from model import Head, MathTransformer


def test_scaled_dot_product_attention_matches_manual_reference():
    torch.manual_seed(7)
    head = Head(n_embd=16, head_size=8, block_size=12, dropout=0.0)
    head.eval()
    x = torch.randn(2, 9, 16)

    with torch.no_grad():
        key = head.key(x)
        query = head.query(x)
        value = head.value(x)
        weights = query @ key.transpose(-2, -1) * (key.shape[-1] ** -0.5)
        weights = weights.masked_fill(
            head.tril[: x.size(1), : x.size(1)] == 0, float("-inf")
        )
        expected = F.softmax(weights, dim=-1) @ value

    torch.testing.assert_close(head(x), expected, rtol=1e-5, atol=1e-6)


def test_rotary_attention_and_transformer_forward_with_finite_gradients():
    torch.manual_seed(7)
    model = MathTransformer(
        vocab_size=13,
        block_size=12,
        n_embd=16,
        n_head=2,
        n_layer=1,
        dropout=0,
        position_encoding="rotary",
    )
    inputs = torch.randint(0, 13, (2, 8))
    logits, loss = model(inputs, targets=inputs)
    loss.backward()

    assert model.position_embedding is None
    assert logits.shape == (2, 8, 13)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(loss)


def test_rotary_attention_requires_even_head_dimension():
    try:
        Head(
            n_embd=12,
            head_size=3,
            block_size=8,
            dropout=0,
            position_encoding="rotary",
        )
    except ValueError as error:
        assert "even head size" in str(error)
    else:
        raise AssertionError("Odd rotary head dimensions should be rejected")
