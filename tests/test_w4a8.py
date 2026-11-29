"""W4A8 expert banks (Comfy-Org's ming_image_0.2_ling_mini_2.0_w4a8 text encoder) against comfy-kitchen's own eager
quantizer and dequantizer: the INT8 grid and the dequantized weight bit for bit, the rotated-input linear close."""

import json

import pytest
import torch
import torch.nn.functional as F

from forge_ming.native import checkpoints as ck
from forge_ming.native import ling
from tests.conftest import headers

eager = pytest.importorskip("comfy_kitchen.backends.eager.w4a8_int8")

# the experts' comfy_quant in the real file (read from it; the header fixture has no data)
FILE_CONF = {"format": "asym_w4a8_int8", "group_size": 16, "convrot": True, "convrot_groupsize": 256,
             "num_experts": 256}


def _conf(**conf):
    return torch.tensor(list(json.dumps(conf).encode()), dtype=torch.uint8)


def _quantize(weight, rotation, codebook=True):
    """comfy-kitchen's quantizer per expert, stacked as Comfy-Org's file stores the bank."""
    parts = [eager.quantize_w4a8_int8_weight(w, group_size=16, convrot_groupsize=rotation, codebook=codebook)
             for w in weight]
    qdata, s_rel, s_channel = (torch.stack([p[i] for p in parts]) for i in range(3))
    return qdata, s_rel, s_channel, parts[0][4]


def _bank(weight, rotation=256, codebook=True):
    experts, out_features, in_features = weight.shape
    qdata, s_rel, s_channel, table = _quantize(weight, rotation, codebook)
    sd = {"weight": qdata, "weight_s_rel": s_rel, "weight_s_channel": s_channel,
          "comfy_quant": _conf(**{**FILE_CONF, "convrot_groupsize": rotation, "num_experts": experts})}
    if table is not None:
        sd["weight_codebook"] = table
    bank = ling.ExpertBank(experts, in_features, out_features)
    errors = []
    bank._load_from_state_dict(sd, "", {}, True, [], [], errors)
    assert not errors and not sd and bank.convrot == rotation and bank.group_size == 16
    return bank, (qdata, s_rel, s_channel, table)


@pytest.fixture(scope="module")
def bank():
    torch.manual_seed(0)
    weight = torch.randn(3, 64, 512) * 0.05
    return weight, *_bank(weight)


def test_int8_grid_is_comfy_kitchens(bank):
    _, b, (qdata, s_rel, _, table) = bank
    assert table is not None
    for e in range(3):
        assert torch.equal(b.int8_grid(e, "cpu"), eager._dequant_int4_grouped_to_int8(qdata[e], s_rel[e], table, 16))


def test_dequantized_weight_is_comfy_kitchens(bank):
    _, b, (qdata, s_rel, s_channel, table) = bank
    for dtype in (torch.bfloat16, torch.float32):
        for e in range(3):
            reference = eager.dequantize_w4a8_int8_weight(qdata[e], s_rel[e], s_channel[e], codebook=table,
                                                          group_size=16, convrot_groupsize=256, output_dtype=dtype)
            assert torch.equal(b.dequantize(e, dtype), reference), (dtype, e)


def test_rotated_input_linear(bank):
    weight, b, (qdata, s_rel, s_channel, table) = bank
    x = torch.randn(9, 512)
    for e in range(3):
        reference = F.linear(x.bfloat16(), eager.dequantize_w4a8_int8_weight(
            qdata[e], s_rel[e], s_channel[e], codebook=table, output_dtype=torch.bfloat16)).float()
        ours = b.linear(ling.rotate(x.bfloat16(), 256), e).float()
        assert (ours - reference).norm() / reference.norm() < 1e-2
        exact = x @ weight[e].T  # 4-bit weights: a coarse match only
        assert (b.linear(ling.rotate(x, 256), e) - exact).norm() / exact.norm() < 0.15


def test_uniform_codes_without_codebook():
    torch.manual_seed(1)
    weight = torch.randn(2, 32, 256) * 0.05
    b, (qdata, s_rel, s_channel, table) = _bank(weight, codebook=False)
    assert table is None and b.weight_codebook is None
    for e in range(2):
        assert torch.equal(b.int8_grid(e, "cpu"), eager._dequant_int4_grouped_to_int8(qdata[e], s_rel[e], None, 16))
        assert torch.equal(b.dequantize(e, torch.float32), eager.dequantize_w4a8_int8_weight(
            qdata[e], s_rel[e], s_channel[e], output_dtype=torch.float32))


def test_dtype_cast_keeps_the_scales(bank):
    # a module-wide .to(dtype) must not round the FP32 row scales or the codebook
    _, b, _ = bank
    before = [b.dequantize(e, torch.float32) for e in range(3)]
    cast = ling.ExpertBank(3, 512, 64)
    cast._buffers.update(b._buffers)
    cast.convrot, cast.group_size = b.convrot, b.group_size
    cast.to(torch.bfloat16)
    assert all(torch.equal(cast.dequantize(e, torch.float32), before[e]) for e in range(3))


def test_moe_with_w4a8_banks_matches_dequantized(monkeypatch):
    # BailingExperts' rotated-input path against the same experts as plain float matrices
    for name, value in dict(HIDDEN=32, MOE_INTERMEDIATE=16, EXPERTS=4).items():
        monkeypatch.setattr(ling, name, value)
    torch.manual_seed(2)
    experts = ling.BailingExperts()
    plain = ling.BailingExperts()
    for name in ("gate_up_proj", "down_proj"):
        target = getattr(experts, name)
        weight = torch.randn(4, target.out_features, target.in_features) * 0.2
        bank, _ = _bank(weight, rotation=16)
        setattr(experts, name, bank)
        getattr(plain, name)._buffers["weight"] = torch.stack([bank.dequantize(e, torch.float32) for e in range(4)])
    x = torch.randn(6, 32)
    idx = torch.randint(0, 4, (6, 2))
    w = torch.rand(6, 2)
    ours, reference = experts(x, idx, w), plain(x, idx, w)
    assert (ours - reference).abs().max() < 1e-4 * reference.abs().max().clamp_min(1)


def test_file_banks_load(monkeypatch):
    # every expert bank of the real file's header loads (meta tensors, the real comfy_quant), and no key is left over
    sd = ck.prepare_text_encoder(dict(headers("ming_image_0.2_ling_mini_2.0_w4a8")))
    with torch.device("meta"):
        te = ling.MingTextEncoder()
    dtypes = {"I8": torch.int8, "F8_E4M3": torch.float8_e4m3fn, "F32": torch.float32}
    loaded = 0
    for name, module in te.named_modules():
        if not isinstance(module, ling.ExpertBank):
            continue
        prefix = f"{name}."
        state = {k[len(prefix):]: torch.empty(v["shape"], dtype=dtypes[v["dtype"]], device="meta")
                 for k, v in sd.items() if k.startswith(prefix) and not k.endswith("comfy_quant")}
        assert set(state) == {"weight", "weight_s_rel", "weight_s_channel", "weight_codebook"}, name
        state["comfy_quant"] = _conf(**FILE_CONF)
        errors = []
        module._load_from_state_dict(state, "", {}, True, [], [], errors)
        assert not errors and not state and module.group_size == 16 and module.convrot == 256, (name, errors)
        loaded += 1
    assert loaded == 2 * 19
    # the rest of the file is the INT8 ConvRot text encoder's (the existing path)
    int8 = ck.prepare_text_encoder(dict(headers("ming_image_0.2_ling_mini_2.0_int8_convrot")))
    assert {k for k in sd if ".experts." not in k} == {k for k in int8 if ".experts." not in k}


def test_bad_w4a8_banks_are_refused():
    weight = torch.zeros(2, 8, 16, dtype=torch.int8)
    sd = {"weight": weight, "weight_s_rel": torch.ones(2, 8, 1), "weight_s_channel": torch.ones(2, 8),
          "comfy_quant": _conf(**FILE_CONF)}
    errors = []
    ling.ExpertBank(2, 32, 8)._load_from_state_dict(sd, "", {}, True, [], [], errors)
    assert errors and "W4A8" in errors[0]
    errors = []
    ling.ExpertBank(2, 32, 8)._load_from_state_dict({"weight": weight, "comfy_quant": _conf(format="nvfp4")},
                                                    "", {}, True, [], [], errors)
    assert errors and "nvfp4" in errors[0]
