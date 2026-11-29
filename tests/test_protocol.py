import math
import os

import pytest
import torch

from forge_ming.native import protocol as p
from tests.reference import comfy_ming as ref

TOKENIZER = os.path.join(os.path.dirname(p.__file__), "huggingface", "ming-image", "tokenizer")


def test_video_rope_matches_comfyui():
    blocks = [(30, 1, p.QUERY_TOKENS)]
    length = 30 + p.QUERY_TOKENS + 1
    cos, sin = p.ling_rope(length, blocks, 64, 600000.0)
    rcos, rsin, _ = ref.freqs_cis(length, blocks, "cpu")
    assert torch.equal(cos, rcos)
    # ComfyUI keeps the half-width sin; ours is repeated for the split-half rotation
    assert torch.equal(sin[..., :32], rsin) and torch.equal(sin[..., 32:], rsin)
    # several blocks, a 2-D one too
    blocks = [(3, 2, 3), (12, 1, 5)]
    t, _h, _w = p.video_rope_positions(20, blocks)
    rcos, _, _ = ref.freqs_cis(20, blocks, "cpu")
    assert torch.equal(p.ling_rope(20, blocks, 64, 600000.0)[0], rcos)
    assert t[3:9].unique().numel() == 1  # one text position for the whole image


def test_query_expansion():
    ids = [1, 2, p.IMAGE_START_ID, p.IMAGE_PATCH_ID, p.IMAGE_END_ID]
    expanded, start = p.expand_query(ids)
    assert start == 3 and len(expanded) == 4 + p.QUERY_TOKENS and expanded[-1] == p.IMAGE_END_ID
    with pytest.raises(ValueError):
        p.expand_query([1, 2])


def test_pack_round_trip():
    caption = torch.randn(p.QUERY_TOKENS, p.CAPTION_DIM)
    direct = torch.randn(300, p.CONTEXT_DIM)
    packed = p.pack(caption, direct)
    assert packed.shape == (1 + p.QUERY_TOKENS + 300, p.CONTEXT_DIM)
    batch = torch.stack((packed, packed)).to(torch.bfloat16)
    c, d = p.unpack(batch)
    assert torch.equal(c[0], caption.to(torch.bfloat16)) and torch.equal(d[1], direct.to(torch.bfloat16))
    zero = p.zeros_like_packed(packed)
    c, d = p.unpack(zero[None])
    assert c.abs().sum() == 0 and d.abs().sum() == 0 and d.shape[1] == 300
    with pytest.raises(ValueError, match="another model"):
        p.unpack(torch.zeros(1, 10, p.CONTEXT_DIM))


@pytest.mark.parametrize("steps", [2, 8, 12, 30])
@pytest.mark.parametrize("size", [(64, 64), (128, 128), (256, 256), (192, 128)])
def test_schedule_matches_upstreams_scheduler(steps, size):
    diffusers = pytest.importorskip("diffusers")
    scheduler = diffusers.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=6.0, use_dynamic_shifting=True)
    # upstream's pipeline: mu by size, sigma_min forced to 0 before set_timesteps
    tokens = (size[0] // 2) * (size[1] // 2)
    if tokens >= 4096:
        base, top, high = 256, tokens, 1.35
    else:
        base, top, high = 256, 4096, 1.15
    m = (high - 0.5) / (top - base)
    mu = tokens * m + (0.5 - m * base)
    assert math.isclose(p.dynamic_mu(*size), mu, rel_tol=1e-9)
    scheduler.sigma_min = 0.0
    scheduler.set_timesteps(steps, mu=mu)
    theirs = scheduler.sigmas.float()
    ours = p.schedule(steps, math.exp(mu))
    # upstream's grid ends 0, 0 (a last step that changes nothing); ours stops at the first 0
    assert torch.allclose(ours, theirs[:-1], atol=1e-5)
    assert theirs[-1] == 0 and theirs[-2] == 0


def test_dynamic_shift():
    assert math.isclose(p.dynamic_shift(128, 128), math.exp(1.35))  # 1024 x 1024
    assert math.isclose(p.dynamic_shift(256, 256), math.exp(1.35))  # 2048 x 2048
    assert p.dynamic_shift(64, 64) < math.exp(1.15)


def test_template_tokens():
    transformers = pytest.importorskip("transformers")
    tokenizer = transformers.PreTrainedTokenizerFast.from_pretrained(TOKENIZER)
    ids = tokenizer.encode(p.prompt_text("A red fox"), add_special_tokens=False)
    assert ids[-3:] == [p.IMAGE_START_ID, p.IMAGE_PATCH_ID, p.IMAGE_END_ID]
    assert tokenizer.convert_tokens_to_ids("<|endoftext|>") == p.PAD_ID
    # the same 32 tokens ComfyUI's template gives for this prompt (checked against tokenizers directly)
    assert len(ids) == 32 and ids[0] == 157151


def test_template_with_references():
    # ComfyUI's MingImageTokenizer: the image blocks lead the user turn, "\n\n" between them, "\n" before the text
    text = p.prompt_text("make it blue", references=2)
    assert "<role>HUMAN</role>" + p.IMAGE_BLOCK + "\n\n" + p.IMAGE_BLOCK + "\nmake it blue<|role_end|>" in text
    assert text.endswith("<role>ASSISTANT</role>" + p.IMAGE_BLOCK)
    assert p.prompt_text("a fox", references=0) == p.prompt_text("a fox")


def test_template_tokens_with_references():
    transformers = pytest.importorskip("transformers")
    tokenizer = transformers.PreTrainedTokenizerFast.from_pretrained(TOKENIZER)
    plain = tokenizer.encode(p.prompt_text("make it blue"), add_special_tokens=False)
    ids = tokenizer.encode(p.prompt_text("make it blue", references=2), add_special_tokens=False)
    positions = p.image_patches(ids, references=2)
    assert len(positions) == 3 and positions[-1] == len(ids) - 2
    for position in positions:
        assert ids[position - 1] == p.IMAGE_START_ID and ids[position + 1] == p.IMAGE_END_ID
    # the system part is untouched, the user turn starts with the first block
    assert ids[:positions[0] - 1] == plain[:positions[0] - 1]
    with pytest.raises(ValueError, match="3 <imagePatch>"):
        p.image_patches(plain, references=2)


def test_video_rope_with_reference_blocks():
    # a 24 x 24 reference block (a 672 x 672 picture), text, a second 16 x 20 block, text, the query block
    blocks = [(30, 24, 24), (30 + 576 + 3, 16, 20), (30 + 576 + 3 + 320 + 40, 1, p.QUERY_TOKENS)]
    length = blocks[-1][0] + p.QUERY_TOKENS + 1
    cos, _sin = p.ling_rope(length, blocks, 64, 600000.0)
    rcos, _, _ = ref.freqs_cis(length, blocks, "cpu")
    assert torch.equal(cos, rcos)
    t, h, w = p.video_rope_positions(length, blocks)
    # the reference takes one text position, its grid centred there
    assert t[30:30 + 576].unique().tolist() == [30.0] and t[30 + 576] == 31
    assert h[30] == 30 - 11 and w[30 + 23] == 30 + 12
    assert p.vision_block(48, 48) == (24, 24)


@pytest.mark.parametrize("text, layers", [
    ("Decompose this image into 3 layers.", 3),
    ("decompose this image into 1 layer", 1),
    ("Decompose this image into 5 layers with the following specifications:\n\nNumber of layers: 5\nLayer 1: ...", 5),
    ("A poster.\nNumber of layers: 7\nLayer 1: the title", 7),
    ("Number of layers: many", p.LAYER_DEFAULT),
    ("", p.LAYER_DEFAULT),
    ("a flat design", p.LAYER_DEFAULT),
])
def test_layer_count(text, layers):
    assert p.parse_layers(text) == layers


def test_layer_asset_prompt():
    # upstream's assets/layer_decompose_5layers.txt opening and its count line
    text = ("Decompose this image into 5 layers with the following specifications:\n\nNumber of layers: 5\n"
            "Layer 1: A large solid crimson-red circle in the upper-left quadrant.\n")
    assert p.parse_layers(text) == 5
    assert p.parse_layers(p.layer_prompt(4)) == 4 and p.layer_prompt() == "Decompose this image into 5 layers."
    assert p.padded(261) == 288 and p.padded(288) == 288 and p.padded(1) == 32
