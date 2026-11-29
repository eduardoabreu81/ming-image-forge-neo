import pytest
import torch

from forge_ming.native import checkpoints as ck
from tests.conftest import headers, metadata

QUANT = (".comfy_quant", ".weight_scale", ".weight_s_rel", ".weight_s_channel", ".weight_codebook")


def test_dit_detected():
    for name in ("ming_image_0.2_design_bf16", "ming_image_0.2_design_int8_convrot"):
        config = ck.detect(headers(name))
        assert config["image_model"] == ck.IMAGE_MODEL and config["dim"] == 3840 and config["n_layers"] == 30
        assert config["cap_feat_dim"] == 2560


def test_z_image_is_not_ming():
    sd = dict(headers("ming_image_0.2_design_int8_convrot"))
    sd["cap_pad_token"] = {"shape": [1, 3840]}
    assert ck.detect(sd) is None
    assert ck.detect(headers("ming_image_vae_bf16")) is None


def test_bf16_names_become_comfys():
    bf16 = dict(headers("ming_image_0.2_design_bf16"))
    ck.convert_dit(bf16)
    int8 = {k: v for k, v in headers("ming_image_0.2_design_int8_convrot").items()
            if not k.endswith(QUANT) and not k.endswith(ck.DIT_DROPPED_SUFFIXES)}
    assert set(bf16) == set(int8)
    for key, value in bf16.items():
        assert tuple(value["shape"]) == tuple(int8[key]["shape"]), key


LAYER = "ming_image_0.1_design_layer_int8_convrot"
LAYER_BF16 = "ming_image_0.1_design_layer_bf16"
LAYER_TE = "ming_image_0.1_ling_mini_2.0_layer_int8_convrot"


def test_layer_dit_detected_by_its_metadata():
    # Design-Layer has Z-Image's learned pad tokens; Comfy-Org's metadata names it
    for name in (LAYER, LAYER_BF16):
        sd = headers(name)
        assert tuple(sd["cap_pad_token"]["shape"]) == (1, 3840) and tuple(sd["x_pad_token"]["shape"]) == (1, 3840)
        assert ck.says_ming(metadata(name))
        config = ck.detect(sd, metadata=metadata(name))
        assert config["pad_tokens_multiple"] == 32 and config["n_layers"] == 30 and config["dim"] == 3840
        # without the metadata it is Z-Image's to load
        assert ck.detect(sd) is None
        assert ck.detect(sd, metadata={"config": '{"transformer": {"image_model": "z_image"}}'}) is None
        # ComfyUI's saved marker does it too
        assert ck.detect(dict(sd, **{ck.MARKER: {"shape": [0]}}))["pad_tokens_multiple"] == 32
    # Design keeps no pad tokens, with or without the metadata
    for name in ("ming_image_0.2_design_int8_convrot", "ming_image_0.2_design_bf16"):
        config = ck.detect(headers(name), metadata=metadata(name))
        assert "pad_tokens_multiple" not in config
    # one pad token alone is not a Ming-Image DiT
    sd = dict(headers(LAYER))
    del sd["x_pad_token"]
    assert ck.detect(sd, metadata=metadata(LAYER)) is None


def test_layer_bf16_names_become_comfys():
    bf16 = dict(headers(LAYER_BF16))
    ck.convert_dit(bf16)
    int8 = {k: v for k, v in headers(LAYER).items()
            if not k.endswith(QUANT) and not k.endswith(ck.DIT_DROPPED_SUFFIXES)}
    assert set(bf16) == set(int8) and "cap_pad_token" in bf16
    sd = dict(headers(LAYER), **{ck.MARKER: {"shape": [0]}})
    ck.convert_dit(sd)
    assert ck.MARKER not in sd


def test_layer_text_encoder_is_told_by_its_name():
    assert set(headers(LAYER_TE)) == set(headers("ming_image_0.2_ling_mini_2.0_int8_convrot"))
    assert ck.is_layer_text_encoder(f"D:/models/text_encoder/{LAYER_TE}.safetensors")
    assert not ck.is_layer_text_encoder("ming_image_0.2_ling_mini_2.0_w4a8.safetensors")
    assert not ck.is_layer_text_encoder(None)


@pytest.mark.parametrize("name", ["ming_image_0.2_ling_mini_2.0_int8_convrot", "ming_image_0.2_ling_mini_2.0_w4a8",
                                  LAYER_TE])
def test_text_encoder_names_are_the_modules(name):
    from forge_ming.native.ling import MingTextEncoder

    sd = ck.prepare_text_encoder(dict(headers(name)))
    # the vision tower and its projection are kept (reference images)
    assert "vision.patch_embed.proj.weight" in sd and "linear_proj.2.weight" in sd
    with torch.device("meta"):
        encoder = MingTextEncoder()
        module = encoder.state_dict()
    weights = {k: v for k, v in sd.items() if not k.endswith(QUANT)}
    if encoder.vision is None:  # no Forge Neo here: its vision tower is not built
        weights = {k: v for k, v in weights.items() if not k.startswith("vision.")}
    assert set(weights) == set(module)
    for key, value in weights.items():
        if key.endswith(("experts.gate_up_proj.weight", "experts.down_proj.weight")):
            continue  # the ExpertBank placeholders are empty until loaded
        assert tuple(value["shape"]) == tuple(module[key].shape), key


def test_text_encoder_file_recognized():
    assert ck.text_encoder_prefix(headers("ming_image_0.2_ling_mini_2.0_int8_convrot")) == ""
    assert ck.text_encoder_prefix(headers("ming_image_0.2_design_bf16")) is None
    with pytest.raises(ValueError, match="Ling"):
        ck.prepare_text_encoder(headers("ming_image_vae_bf16"))
    assert ck.is_vae(headers("ming_image_vae_bf16"))
