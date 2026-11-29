import torch

from forge_ming.native import protocol
from forge_ming.native.text_engine import MingTextEngine, Reference


class _Tokenizer:
    def __init__(self):
        self.texts = []

    def encode(self, text, add_special_tokens=False):
        self.texts.append(text)
        patches = text.count("<imagePatch>")
        return [1, 2] + [protocol.IMAGE_PATCH_ID] * patches


class _Encoder:
    def __init__(self):
        self.calls = []

    def encode(self, ids, device, dtype, pictures=()):
        self.calls.append((ids, [p.clone() for p in pictures]))
        value = float(len(self.calls))
        return torch.full((protocol.QUERY_TOKENS, 4), value), torch.full((3, protocol.CONTEXT_DIM), value)


def test_references_lead_the_prompt_and_key_the_cache():
    tokenizer, encoder = _Tokenizer(), _Encoder()
    engine = MingTextEngine(encoder, tokenizer)
    red, blue = torch.zeros(1, 3, 8, 8), torch.ones(1, 3, 8, 8)
    first = engine.encode("make it blue", "cpu", torch.float32, [Reference(red)])
    assert tokenizer.texts[-1] == protocol.prompt_text("make it blue", references=1)
    ids, pictures = encoder.calls[-1]
    assert ids.count(protocol.IMAGE_PATCH_ID) == 2 and torch.equal(pictures[0], red)
    # the same prompt and picture: cached; another picture: encoded again
    assert engine.encode("make it blue", "cpu", torch.float32, [Reference(red)]) is first
    assert len(encoder.calls) == 1
    engine.encode("make it blue", "cpu", torch.float32, [Reference(blue)])
    assert len(encoder.calls) == 2
    engine.encode("make it blue", "cpu", torch.float32)
    assert len(encoder.calls) == 3 and tokenizer.texts[-1] == protocol.prompt_text("make it blue")
    # upstream's negative: the positive (with its references) zeroed
    zero = engine.negative("", "make it blue", "cpu", torch.float32, [Reference(red)])
    assert len(encoder.calls) == 3 and zero.shape == first.shape
    caption, direct = protocol.unpack(zero[None])
    assert caption.abs().sum() == 0 and direct.abs().sum() == 0


def test_reference_keeps_rgb_on_the_cpu():
    picture = torch.rand(2, 4, 6, 6) * 2 - 1
    reference = Reference(picture)
    assert reference.pixels.shape == (1, 3, 6, 6) and reference.pixels.dtype == torch.float32
    assert Reference(picture.clone()).key == reference.key
    assert Reference(-picture).key != reference.key
