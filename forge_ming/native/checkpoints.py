# Ming-Image support for Forge Neo
# Recognizing Ming-Image's files and bringing their keys to the names the modules use. No Forge imports: the CPU
# tests run it on the real files' headers.
#
# The DiT is Z-Image's NextDiT. Comfy-Org's INT8 build has ComfyUI's names (x_embedder, final_layer, attention.qkv,
# attention.out, q_norm/k_norm), which Forge Neo's NextDiT uses too; the bf16 build has diffusers' (all_x_embedder.2-1,
# all_final_layer.2-1, to_q/to_k/to_v, to_out.0, norm_q/norm_k). Design has no cap_pad_token/x_pad_token, unlike
# Z-Image. Design-Layer has them (learned padding), so only the file's metadata (Comfy-Org's say "ming_image":
# {"config": "{\"transformer\": {\"image_model\": \"ming_image\"}}"}) or ComfyUI's "__ming_image__" marker tells it
# from Z-Image; patches.py hands the metadata of the file being loaded to detect().

import json
import os
import re

IMAGE_MODEL = "ming_image_extension"
TE_NAME = "ming"

DIT_KEYS = ("cap_embedder.1.weight", "layers.0.attention_norm1.weight", "context_refiner.0.ffn_norm1.weight")
DIT_DIM = 3840
TE_PREFIXES = ("", "text_encoders.ming_image.", "text_encoders.")
TE_KEYS = ("thinker.norm.weight", "thinker.embed_tokens.weight", "query_tokens", "proj_directvlm.1.weight")
VAE_KEY = "decoder.middle.0.residual.0.gamma"

# kept out of the text encoder: the language-model head (no text generation) and the tokenizer bytes (the extension
# embeds the same tokenizer); the vision tower and its projection stay (reference images)
TE_DROPPED = ("thinker.lm_head.",)
TE_DROPPED_KEYS = ("tokenizer_json",)
# ComfyUI's per-block attention kernel choice stored next to INT8 weights, not a weight
DIT_DROPPED_SUFFIXES = (".comfy_attention.config",)

MISSING_TE = ("Ming-Image needs its Ling-mini-2.0 text encoder: select ming_image_0.2_ling_mini_2.0_int8_convrot"
              ".safetensors or ..._w4a8.safetensors (Design) or ming_image_0.1_ling_mini_2.0_layer_int8_convrot.safetensors (Design-Layer) "
              "under VAE / Text Encoder")
LAYER_PAD = 32  # Design-Layer's learned padding multiple
MARKER = "__ming_image__"  # ComfyUI's saved marker of a Ming-Image DiT
MISSING_VAE = "Ming-Image needs its autoencoder: select ming_image_vae_bf16.safetensors under VAE / Text Encoder"


def shape_of(value):
    # a torch tensor, or a safetensors header entry {"dtype", "shape", "data_offsets"}
    if isinstance(value, dict):
        return tuple(value["shape"])
    return tuple(value.shape)


def _has(state_dict, prefix, key):
    return f"{prefix}{key}" in state_dict


def says_ming(metadata) -> bool:
    """Whether a file's safetensors metadata names Ming-Image (Comfy-Org's repacks do)."""
    if not isinstance(metadata, dict) or "config" not in metadata:
        return False
    try:
        config = json.loads(metadata["config"])
    except (TypeError, ValueError):
        return False
    transformer = config.get("transformer", {}) if isinstance(config, dict) else {}
    return isinstance(transformer, dict) and transformer.get("image_model") == "ming_image"


def has_pad_tokens(state_dict, prefix: str = "") -> bool:
    return _has(state_dict, prefix, "cap_pad_token") and _has(state_dict, prefix, "x_pad_token")


def is_ming_dit(state_dict, prefix: str = "", metadata=None) -> bool:
    if not all(_has(state_dict, prefix, k) for k in DIT_KEYS):
        return False
    if shape_of(state_dict[f"{prefix}cap_embedder.1.weight"])[0] != DIT_DIM:
        return False
    # Z-Image's pixel-space variant has a decoder net
    if _has(state_dict, prefix, "dec_net.cond_embed.weight"):
        return False
    if _has(state_dict, prefix, "cap_pad_token") or _has(state_dict, prefix, "x_pad_token"):
        # learned pad tokens: Design-Layer, or Z-Image itself, which only the metadata or the marker tells apart
        return has_pad_tokens(state_dict, prefix) and (says_ming(metadata) or _has(state_dict, prefix, MARKER))
    return True


def is_layer_dit(state_dict, prefix: str = "") -> bool:
    return has_pad_tokens(state_dict, prefix)


def is_layer_text_encoder(path) -> bool:
    """Comfy-Org names Design-Layer's text encoder ming_image_0.1_ling_mini_2.0_layer_*; same keys as Design's."""
    return "layer" in os.path.basename(str(path or "")).lower()


def count_blocks(keys, prefix):
    pattern = re.compile(re.escape(prefix) + r"(\d+)\.")
    found = {int(m.group(1)) for k in keys if (m := pattern.match(k))}
    return max(found) + 1 if found else 0


def detect(state_dict, prefix: str = "", metadata=None) -> dict | None:
    """The NextDiT config of a Ming-Image DiT (Forge Neo's names), or None when it is not one. A Design-Layer DiT
    gets pad_tokens_multiple (learned padding, Forge's NextDiT then holds the pad tokens)."""
    if not is_ming_dit(state_dict, prefix, metadata):
        return None
    cap = shape_of(state_dict[f"{prefix}cap_embedder.1.weight"])
    layer = {"pad_tokens_multiple": LAYER_PAD} if is_layer_dit(state_dict, prefix) else {}
    return {
        **layer,
        "image_model": IMAGE_MODEL,
        "patch_size": 2,
        "in_channels": 16,
        "dim": cap[0],
        "cap_feat_dim": cap[1],
        "n_layers": count_blocks(list(state_dict.keys()), f"{prefix}layers."),
        "n_refiner_layers": 2,
        "n_heads": 30,
        "n_kv_heads": 30,
        "qk_norm": True,
        "axes_dims": [32, 48, 48],
        # upstream's transformer config; the RoPE tables are computed per call
        "axes_lens": [20480, 512, 512],
        "rope_theta": 256.0,
        "ffn_dim_multiplier": 8.0 / 3.0,
        "z_image_modulation": True,
        "time_scale": 1000.0,
    }


DIFFUSERS_NAMES = (
    ("all_x_embedder.2-1.", "x_embedder."),
    ("all_final_layer.2-1.", "final_layer."),
    (".attention.to_out.0.", ".attention.out."),
    (".attention.norm_q.", ".attention.q_norm."),
    (".attention.norm_k.", ".attention.k_norm."),
)


def convert_dit(state_dict: dict, prefix: str = "") -> None:
    """In place: diffusers names -> Forge Neo's NextDiT names (q, k and v concatenated into qkv); ComfyUI's attention
    configs dropped. A file already in ComfyUI's names is only cleaned."""
    for key in [k for k in state_dict if k.startswith(prefix) and k.endswith(DIT_DROPPED_SUFFIXES)]:
        del state_dict[key]
    state_dict.pop(f"{prefix}{MARKER}", None)
    for key in [k for k in state_dict if k.startswith(prefix)]:
        name = key[len(prefix):]
        new = name
        for old, replacement in DIFFUSERS_NAMES:
            if old.startswith("."):
                new = new.replace(old, replacement)
            elif new.startswith(old):
                new = replacement + new[len(old):]
        if new != name:
            state_dict[prefix + new] = state_dict.pop(key)
    for q_key in [k for k in state_dict if k.startswith(prefix) and k.endswith(".attention.to_q.weight")]:
        base = q_key[: -len("to_q.weight")]
        q = state_dict.pop(q_key)
        k = state_dict.pop(f"{base}to_k.weight")
        v = state_dict.pop(f"{base}to_v.weight")
        state_dict[f"{base}qkv.weight"] = _cat(q, k, v)


def _cat(*values):
    if isinstance(values[0], dict):  # headers, in the tests
        shape = list(values[0]["shape"])
        shape[0] = sum(v["shape"][0] for v in values)
        return {"dtype": values[0]["dtype"], "shape": shape}
    import torch

    return torch.cat(values, dim=0)


def text_encoder_prefix(state_dict) -> str | None:
    if not isinstance(state_dict, dict) or len(state_dict) <= 16:
        return None
    return next((p for p in TE_PREFIXES if all(f"{p}{k}" in state_dict for k in TE_KEYS)), None)


def prepare_text_encoder(state_dict: dict) -> dict:
    """The text encoder's keys under MingTextEncoder's names, the unused parts left out (keys move out)."""
    prefix = text_encoder_prefix(state_dict)
    if prefix is None:
        raise ValueError(MISSING_TE)
    out = {}
    for key in [k for k in state_dict if k.startswith(prefix)]:
        name = key[len(prefix):]
        value = state_dict.pop(key)
        if name.startswith(TE_DROPPED) or name in TE_DROPPED_KEYS:
            continue
        out[name] = value
    return out


def is_vae(state_dict) -> bool:
    return isinstance(state_dict, dict) and VAE_KEY in state_dict and len(state_dict) > 16


def check_vae(state_dict) -> None:
    if not is_vae(state_dict):
        raise ValueError(MISSING_VAE)
