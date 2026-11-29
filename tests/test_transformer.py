import pytest
import torch
import torch.nn as nn

from forge_ming.native import protocol
from forge_ming.native import transformer as tr

CHANNELS = 4
PATCH = 2
PIXELS = PATCH * PATCH * CHANNELS


class _Recorder(nn.Module):
    """A refiner or joint block that records what it sees and changes nothing."""

    def __init__(self, log, name):
        super().__init__()
        self.log, self.name = log, name

    def forward(self, x, mask, freqs, *rest, transformer_options={}):
        self.log.append((self.name, x.detach().clone()))
        return x


class _Rope(nn.Module):
    def __init__(self, log):
        super().__init__()
        self.log = log

    def forward(self, ids):
        self.log.append(("ids", ids.clone()))
        return torch.zeros(ids.shape[0], 1, ids.shape[1], 2)


class _Final(nn.Module):
    def forward(self, x, t):
        return x[..., :PIXELS]


class _TinyDiT(tr.MingForward, nn.Module):
    """NextDiT's interface with stand-in parts: x_embedder copies the patch into the first PIXELS features and
    final_layer reads them back, the blocks record their input, so the output is the negated input."""

    def __init__(self, learned=False):
        super().__init__()
        self.log = []
        dim = protocol.CONTEXT_DIM
        self.patch_size, self.out_channels, self.time_scale = PATCH, CHANNELS, 1000.0
        self.x_embedder = nn.Linear(PIXELS, dim, bias=False)
        with torch.no_grad():
            self.x_embedder.weight.zero_()
            self.x_embedder.weight[:PIXELS] = torch.eye(PIXELS)
        self.cap_embedder = nn.Sequential(nn.Identity(), nn.Linear(8, dim))
        self.t_embedder = lambda t, dtype: torch.zeros(t.shape[0], 4, dtype=dtype)
        self.rope_embedder = _Rope(self.log)
        self.context_refiner = nn.ModuleList([_Recorder(self.log, "context")])
        self.noise_refiner = nn.ModuleList([_Recorder(self.log, "noise")])
        self.layers = nn.ModuleList([_Recorder(self.log, "joint")])
        self.final_layer = _Final()
        self.pad_tokens_multiple = 32 if learned else None
        if learned:
            self.cap_pad_token = nn.Parameter(torch.full((1, dim), 7.0))
            self.x_pad_token = nn.Parameter(torch.full((1, dim), 9.0))
        self.ming_references = []

    def seen(self, name):
        return next(x for n, x in self.log if n == name)


def _context(batch=1, direct=5):
    caption = torch.randn(protocol.QUERY_TOKENS, 8)
    packed = protocol.pack(caption, torch.randn(direct, protocol.CONTEXT_DIM))
    return packed[None].repeat(batch, 1, 1)


def test_design_one_frame_positions():
    dit = _TinyDiT()
    x = torch.randn(2, CHANNELS, 1, 8, 12)
    out = dit(x, torch.full((2,), 0.5), _context())
    assert out.shape == x.shape and torch.allclose(out, -x)
    ids = dit.log[0][1]
    caption = protocol.QUERY_TOKENS + 5
    # zero-masked padding: no pad tokens, the image starts at ceil32(caption) + 1
    assert ids.shape[1] == caption + 4 * 6
    assert torch.equal(ids[0, :caption, 0], torch.arange(caption, dtype=torch.float32) + 1)
    image = ids[0, caption:]
    assert image[:, 0].unique().tolist() == [protocol.padded(caption) + 1]
    assert image[:, 1].max() == 3 and image[:, 2].max() == 5
    # 4-D latents work too
    assert dit(x[:, :, 0], torch.full((2,), 0.5), _context()).shape == x[:, :, 0].shape
    # a Design checkpoint makes one frame
    with pytest.raises(ValueError, match="one frame"):
        dit(torch.randn(1, CHANNELS, 3, 8, 8), torch.ones(1), _context())


def test_references_follow_the_target_and_are_dropped():
    dit = _TinyDiT()
    references = [torch.randn(1, CHANNELS, 1, 8, 12), torch.randn(1, CHANNELS, 10, 6)]
    dit.ming_references = references
    x = torch.randn(2, CHANNELS, 1, 8, 12)
    out = dit(x, torch.full((2,), 0.5), _context())
    assert torch.allclose(out, -x)  # only the target comes out
    caption = protocol.QUERY_TOKENS + 5
    start = protocol.padded(caption) + 1
    ids = dit.log[0][1][0, caption:]
    assert ids.shape[0] == 24 + 24 + 15
    assert ids[:24, 0].unique().tolist() == [start]
    assert ids[24:48, 0].unique().tolist() == [start + 1]
    assert ids[48:, 0].unique().tolist() == [start + 2] and ids[48:, 1].max() == 4 and ids[48:, 2].max() == 2
    # the clean reference tokens, the same for every batch item (cond and uncond alike)
    noise = dit.seen("noise")
    tokens, _, _ = tr.patchify(references[0][:, :, 0], PATCH)
    assert torch.allclose(noise[:, 24:48, :PIXELS], tokens.expand(2, -1, -1))


def test_layer_frames_and_learned_padding():
    dit = _TinyDiT(learned=True)
    dit.ming_references = [torch.randn(1, CHANNELS, 1, 8, 12)]
    frames = 4  # the composite and three layers
    x = torch.randn(1, CHANNELS, frames, 8, 12)
    out = dit(x, torch.full((1,), 0.25), _context())
    assert out.shape == x.shape and torch.allclose(out, -x)
    caption = protocol.QUERY_TOKENS + 5
    padded = protocol.padded(caption)
    ids = dit.log[0][1][0]
    # the caption padded with cap_pad_token, its positions continuing
    assert torch.equal(ids[:padded, 0], torch.arange(padded, dtype=torch.float32) + 1)
    context = dit.seen("context")
    assert context.shape[1] == padded and torch.all(context[0, caption:] == 7.0)
    # frame f at ceil32(caption) + 1 + f, the reference after the last frame, then x_pad_token at (0, 0, 0)
    image = ids[padded:]
    tokens = (frames + 1) * 24
    assert image.shape[0] == protocol.padded(tokens)
    for f in range(frames + 1):
        assert image[f * 24:(f + 1) * 24, 0].unique().tolist() == [padded + 1 + f]
    assert torch.all(image[tokens:] == 0)
    noise = dit.seen("noise")
    assert noise.shape[1] == protocol.padded(tokens) and torch.all(noise[0, tokens:] == 9.0)
    joint = dit.seen("joint")
    assert joint.shape[1] == padded + protocol.padded(tokens)


def test_patchify_round_trip():
    x = torch.randn(2, CHANNELS, 3, 8, 10)
    tokens = torch.cat([tr.patchify(x[:, :, f], PATCH)[0] for f in range(3)], dim=1)
    assert torch.equal(tr.unpatchify(tokens, 3, 4, 5, PATCH, CHANNELS), x)
    # odd sizes are padded to the patch (circularly) and cut back by the caller
    tokens, rows, columns = tr.patchify(torch.randn(1, CHANNELS, 7, 9), PATCH)
    assert (rows, columns) == (4, 5) and tokens.shape == (1, 20, PIXELS)
