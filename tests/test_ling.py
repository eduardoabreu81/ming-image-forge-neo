import json

import pytest
import torch

from forge_ming.native import ling


def test_hadamard_matches_comfy_kitchen():
    ck = pytest.importorskip("comfy_kitchen.tensor.int8_utils")
    for size in (4, 16, 256):
        assert torch.allclose(ling.hadamard(size, "cpu", torch.float32), ck._build_hadamard(size), atol=0)
    x = torch.randn(5, 512)
    assert torch.allclose(ling.rotate(x, 256), ck._rotate_activation(x, ck._build_hadamard(256), 256), atol=1e-6)


def _quantized_bank(weight, group):
    """An ExpertBank loaded from INT8 ConvRot data made from float weights (E, out, in), as Comfy-Org's tool does:
    the input dimension rotated in groups, then per-row symmetric INT8."""
    experts, out_features, in_features = weight.shape
    rotated = ling.rotate(weight, group)  # W H: H symmetric, so (x H) (W H)^T = x W^T
    scale = rotated.abs().amax(dim=-1, keepdim=True) / 127.0
    qdata = torch.round(rotated / scale).clamp(-127, 127).to(torch.int8)
    bank = ling.ExpertBank(experts, in_features, out_features)
    conf = json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": group,
                       "num_experts": experts}).encode()
    sd = {"weight": qdata, "weight_scale": scale, "comfy_quant": torch.tensor(list(conf), dtype=torch.uint8)}
    errors = []
    bank._load_from_state_dict(sd, "", {}, True, [], [], errors)
    assert not errors and bank.convrot == group and not sd
    return bank


def test_int8_convrot_expert_matches_float():
    torch.manual_seed(0)
    weight = torch.randn(3, 64, 512) * 0.05
    bank = _quantized_bank(weight, 256)
    x = torch.randn(7, 512)
    ours = bank.linear(ling.rotate(x, 256), 1)
    exact = x @ weight[1].T
    assert (ours - exact).abs().max() < 0.02 * exact.abs().max()


def test_bf16_bank_and_wrong_shapes():
    bank = ling.ExpertBank(2, 8, 4)
    errors = []
    bank._load_from_state_dict({"weight": torch.randn(2, 4, 8)}, "", {}, True, [], [], errors)
    assert not errors and bank.weight_scale is None and bank.convrot == 0
    x = torch.randn(3, 8)
    assert torch.allclose(bank.linear(x, 1), x @ bank.weight[1].T)
    errors = []
    ling.ExpertBank(2, 8, 4)._load_from_state_dict({"weight": torch.randn(2, 8, 4)}, "", {}, True, [], [], errors)
    assert errors


@pytest.fixture
def tiny(monkeypatch):
    for name, value in dict(HIDDEN=32, INTERMEDIATE=48, MOE_INTERMEDIATE=16, LAYERS=3, HEADS=4, KV_HEADS=2,
                            HEAD_DIM=8, ROPE_DIM=8, EXPERTS=16, TOP_K=4, GROUPS=4, TOP_GROUPS=2, C_HIDDEN=24,
                            C_INTERMEDIATE=32, C_LAYERS=2, C_HEADS=3, C_KV_HEADS=1, C_HEAD_DIM=8, VOCAB=157300,
                            CAPTION_DIM=20, CONTEXT_DIM=40, VISION_OUT=12).items():
        monkeypatch.setattr(ling, name, value)
    # the captured layers of the 20-layer model, scaled to 3
    monkeypatch.setattr(ling.protocol, "CAPTURE_LAYERS", (1, 2))


def test_moe_matches_a_token_by_token_loop(tiny):
    torch.manual_seed(1)
    moe = ling.BailingSparseMoe()
    for bank in (moe.experts.gate_up_proj, moe.experts.down_proj):
        bank._buffers["weight"] = torch.randn(ling.EXPERTS, bank.out_features, bank.in_features) * 0.2
    moe.gate.expert_bias.data.normal_()
    x = torch.randn(1, 6, ling.HIDDEN)
    image = torch.tensor([[False, False, True, True, True, False]])
    out = moe(x, image)
    expected = []
    for i in range(6):
        gate = moe.image_gate if image[0, i] else moe.gate
        idx, weight = gate(x[0, i:i + 1])
        total = torch.zeros(ling.HIDDEN)
        for e, w in zip(idx[0].tolist(), weight[0].tolist()):
            g, u = moe.experts.gate_up_proj.linear(x[0, i:i + 1], e).chunk(2, dim=-1)
            total += moe.experts.down_proj.linear(torch.nn.functional.silu(g) * u, e)[0] * w
        expected.append(total + moe.shared_experts(x[0, i]))
    assert torch.allclose(out[0], torch.stack(expected), atol=1e-5)


def test_routing_follows_groups(tiny):
    gate = ling.BailingGate()
    torch.manual_seed(2)
    gate.proj.weight.data.normal_()
    idx, weight = gate(torch.randn(5, ling.HIDDEN))
    groups = idx // (ling.EXPERTS // ling.GROUPS)
    assert all(len(set(g.tolist())) <= ling.TOP_GROUPS for g in groups)
    assert torch.allclose(weight.sum(-1), torch.full((5,), ling.ROUTED_SCALE), atol=1e-5)


def test_text_encoder_shapes(tiny):
    from forge_ming.native import protocol

    torch.manual_seed(3)
    te = ling.MingTextEncoder()
    for module in te.modules():
        if isinstance(module, ling.ExpertBank):
            module._buffers["weight"] = torch.randn(module.experts, module.out_features, module.in_features) * 0.1
    ids = [157151, 100, 101, 102, protocol.IMAGE_START_ID, protocol.IMAGE_PATCH_ID, protocol.IMAGE_END_ID]
    caption, direct = te.encode(ids, "cpu", torch.float32)
    assert caption.shape == (protocol.QUERY_TOKENS, 20) and direct.shape == (4, 40)
    assert torch.isfinite(caption).all() and torch.isfinite(direct).all()


class _Vision(torch.nn.Module):
    """Stand-in for Forge's Qwen2VLVisionTransformer: one VISION_OUT feature per merged 2 x 2 patch, in a known
    order, and a window index that reverses it."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def forward(self, pixels, grid):
        self.seen.append((tuple(pixels.shape), grid.tolist()))
        tokens = int(grid[0, 1] * grid[0, 2]) // 4
        return torch.arange(tokens, dtype=pixels.dtype)[:, None].repeat(1, ling.VISION_OUT) + 1.0

    def get_window_index(self, grid):
        tokens = int(grid[0, 1] * grid[0, 2]) // 4
        return torch.arange(tokens - 1, -1, -1), None


def _process(image, min_pixels, max_pixels):
    # a 56 x 84 picture: 4 x 6 patches of 14 (Forge's process_qwen2vl_images: (patches, 1176) and the grid)
    assert min_pixels == max_pixels == 451584 and image.shape[-1] == 3 and 0 <= image.min() <= image.max() <= 1
    return torch.zeros(24, 1176), torch.tensor([[1, 4, 6]])


def _encoder_with_vision():
    torch.manual_seed(4)
    te = ling.MingTextEncoder()
    for module in te.modules():
        if isinstance(module, ling.ExpertBank):
            module._buffers["weight"] = torch.randn(module.experts, module.out_features, module.in_features) * 0.1
    te.vision, te.process_images, te.vision_reorders = _Vision(), _process, True
    return te


def test_text_encoder_with_references(tiny):
    from forge_ming.native import protocol

    te = _encoder_with_vision()
    block = [protocol.IMAGE_START_ID, protocol.IMAGE_PATCH_ID, protocol.IMAGE_END_ID]
    # system, a reference block, a newline and the text, the query block
    ids = [157151, 100] + block + [101, 102, 103] + block
    pictures = [torch.rand(1, 3, 56, 84) * 2 - 1]
    blocks = []
    original = te.thinker.forward

    def forward(x, b):
        blocks.append(list(b))
        return original(x, b)

    te.thinker.forward = forward
    caption, direct = te.encode(ids, "cpu", torch.float32, pictures=pictures)
    # the reference is a 2 x 3 block (4 x 6 patches merged 2 x 2), the query 1 x 256 after it
    assert blocks == [[(3, 2, 3), (3 + 6 + 5, 1, protocol.QUERY_TOKENS)]]
    # the direct context: every token before the query block's <image>, the reference's among them
    assert caption.shape == (protocol.QUERY_TOKENS, 20) and direct.shape == (3 + 6 + 5 - 1, 40)
    assert torch.isfinite(caption).all() and torch.isfinite(direct).all()
    assert te.vision.seen == [((24, 1176), [[1, 4, 6]])]
    # without the reference the query reads other tokens
    plain_ids = [157151, 100, 101, 102, 103] + block
    plain, _ = te.encode(plain_ids, "cpu", torch.float32)
    assert not torch.allclose(plain, caption)
    with pytest.raises(ValueError, match="2 <imagePatch>"):
        te.encode(ids[:-3], "cpu", torch.float32, pictures=pictures)


def test_vision_tokens_back_in_raster_order(tiny):
    te = _encoder_with_vision()
    with torch.no_grad():
        te.linear_proj[0].weight.fill_(0.0)
        te.linear_proj[0].weight[0, 0] = 1.0
        te.linear_proj[0].bias.fill_(0.0)
        te.linear_proj[2].weight.copy_(torch.eye(ling.HIDDEN))
        te.linear_proj[2].bias.fill_(0.0)
        te.linear_proj[2].bias[1] = 50.0
    picture = torch.zeros(1, 3, 56, 84)
    feats, rows, columns = te.embed_picture(picture, "cpu", torch.float32)
    assert (rows, columns) == (2, 3) and feats.shape == (6, ling.HIDDEN)
    assert torch.allclose(feats.norm(dim=-1), torch.ones(6))  # L2-normalized, as upstream
    order = feats[:, 0] / feats[:, 1]
    assert torch.all(order[1:] > order[:-1])  # the stand-in's order
    te.vision_reorders = False  # Forge's tower leaves the window order: the encoder undoes it
    feats, _, _ = te.embed_picture(picture, "cpu", torch.float32)
    order = feats[:, 0] / feats[:, 1]
    assert torch.all(order[1:] < order[:-1])


def test_references_need_the_vision_tower(tiny):
    from forge_ming.native import protocol

    te = ling.MingTextEncoder()
    assert te.vision is None  # no Forge Neo in the tests
    block = [protocol.IMAGE_START_ID, protocol.IMAGE_PATCH_ID, protocol.IMAGE_END_ID]
    with pytest.raises(RuntimeError, match="vision tower"):
        te.encode([157151] + block + [5] + block, "cpu", torch.float32, pictures=[torch.zeros(1, 3, 56, 56)])
