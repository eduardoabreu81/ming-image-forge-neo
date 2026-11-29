# Ming-Image support for Forge Neo
# The prompt protocol, positions, conditioning layout and sampling grid of Ming-Image, ported from ComfyUI's
# comfy/text_encoders/ming_image.py and upstream's diffusion/pipeline.py (see native/__init__.py). No Forge imports.
#
# The text encoder (Ling-mini-2.0, a MoE LLM) reads a chat turn whose assistant part is one image block,
# "<image><imagePatch></image>": <imagePatch> becomes 256 learned query tokens, whose final hidden states go through a
# small transformer (the connector) to become the DiT's caption features (2560 wide). The hidden states of the prompt
# tokens before the block (captured at layers 5 and 12 and at the output) become a "direct" context (3840 wide). The
# DiT reads both, the caption features first. Reference images (editing, Layer) come before the user's text as image
# blocks of their own, filled by the vision tower; their tokens are part of the direct context.

import math
import re

import torch

IMAGE_PATCH_ID = 157157  # <imagePatch>
IMAGE_START_ID = 157158  # <image>
IMAGE_END_ID = 157159  # </image>
PAD_ID = 156892  # <|endoftext|>
QUERY_TOKENS = 256
CAPTURE_LAYERS = (5, 12)  # the inputs of these layers, and the final norm's output

IMAGE_BLOCK = "<image><imagePatch></image>"
TEMPLATE = ("<role>SYSTEM</role>你是一个友好的AI助手。\n\ndetailed thinking off<|role_end|><role>HUMAN</role>{}"
            "<|role_end|><role>ASSISTANT</role>" + IMAGE_BLOCK)

CAPTION_DIM = 2560
CONTEXT_DIM = 3840
# "alignment_padding_mode": "zero_masked" (Design): the caption is padded to a multiple of 32 with masked zeros, which
# only moves the image's positions; "learned" (Design-Layer): the caption and the image tokens are padded to multiples
# of 32 with learned tokens (cap_pad_token, x_pad_token), which attend like any other
CAPTION_MULTIPLE = 32

# reference images (editing, and the picture a Layer checkpoint decomposes). The vision tower (Qwen2.5-VL's) sees each
# at a fixed pixel count (mllm/preprocessor_config.json: min_pixels = max_pixels = 451584, 672 x 672), in 14-pixel
# patches merged 2 x 2: about 576 tokens per image, a (grid_h / 2) x (grid_w / 2) block in the prompt
VISION_PIXELS = 451584
VISION_MERGE = 2

# Ming-Image-0.1-Design-Layer: the target is N + 1 frames, a composite of the whole picture and then layers 1..N, front
# to back (layer 1 the topmost, the last the background); the count comes from the prompt (upstream's infer.py)
LAYER_DEFAULT = 5
LAYER_PROMPT = "Decompose this image into {} layers."
_LAYERS_PATTERN = re.compile(r"decompose this image into\s+(\d+)\s+layers?")


def prompt_text(text: str, references: int = 0) -> str:
    """The chat turn; reference images lead the user's text, one image block each, separated by blank lines and
    followed by a newline (upstream's processor expands "<IMAGE>\n" per image into "<image>...</image>\n")."""
    if references:
        text = "\n\n".join([IMAGE_BLOCK] * references) + "\n" + text
    return TEMPLATE.format(text)


def image_patches(ids: list[int], references: int = 0) -> list[int]:
    """Where the <imagePatch> placeholders are: one per reference image, then the query block's (the last)."""
    positions = [i for i, token in enumerate(ids) if token == IMAGE_PATCH_ID]
    if len(positions) != references + 1:
        raise ValueError(f"Ming-Image prompt needs {references + 1} <imagePatch> (one per reference image and the "
                         f"generated image's), found {len(positions)}")
    return positions


def expand_query(ids: list[int]) -> tuple[list[int], int]:
    """The ids with <imagePatch> replaced by QUERY_TOKENS placeholders (still IMAGE_PATCH_ID), and where they start."""
    if ids.count(IMAGE_PATCH_ID) != 1:
        raise ValueError("Ming-Image prompt needs exactly one <imagePatch>")
    start = ids.index(IMAGE_PATCH_ID)
    return ids[:start] + [IMAGE_PATCH_ID] * QUERY_TOKENS + ids[start + 1:], start


def vision_block(grid_h: int, grid_w: int) -> tuple[int, int]:
    """The prompt block (rows, columns) of an image the vision tower saw as grid_h x grid_w patches."""
    return grid_h // VISION_MERGE, grid_w // VISION_MERGE


def parse_layers(text: str) -> int:
    """The layer count a Layer prompt asks for: "Decompose this image into N layers", or a line "Number of layers: N";
    upstream's default (5) otherwise."""
    match = _LAYERS_PATTERN.search(text.lower())
    if match:
        return max(1, int(match.group(1)))
    for line in text.splitlines():
        line = line.strip().lower()
        if line.startswith("number of layers:"):
            try:
                return max(1, int(line.split(":", 1)[1].strip()))
            except ValueError:
                pass
    return LAYER_DEFAULT


def layer_prompt(layers: int = LAYER_DEFAULT) -> str:
    return LAYER_PROMPT.format(layers)


def padded(length: int, multiple: int = CAPTION_MULTIPLE) -> int:
    return -(-length // multiple) * multiple


def video_rope_positions(length: int, blocks: list[tuple[int, int, int]], device=None):
    """Ling's "video rope" positions (t, h, w), each (L,) float32: a block of gh x gw tokens starting at `start` takes
    one text position, its tokens an (h, w) grid centred there; tokens after it continue from the next position.
    The query block is a 1 x 256 block. Transcribed from ComfyUI's BailingMoeV2.freqs_cis."""
    t = torch.arange(length, device=device, dtype=torch.float32)
    for start, gh, gw in blocks:
        t[start + gh * gw:] -= gh * gw - 1
    h = t.clone()
    w = t.clone()
    shift = 0
    for start, gh, gw in blocks:
        end = start + gh * gw
        t[start:end] = start - shift
        h[start:end] = start - shift + (torch.arange(gh, device=device) - (gh - 1) // 2).repeat_interleave(gw)
        w[start:end] = start - shift + (torch.arange(gw, device=device) - (gw - 1) // 2).repeat(gh)
        shift += gh * gw - 1
    return t, h, w


def ling_rope(length: int, blocks, rope_dim: int, theta: float, device=None):
    """cos, sin (1, L, rope_dim) of Ling's partial RoPE: the first 24 of the rope_dim / 2 frequencies alternate height
    (even) and width (odd) positions, the rest the time position; split-half rotation."""
    t, h, w = video_rope_positions(length, blocks, device)
    inv_freq = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, device=device, dtype=torch.float32) / rope_dim))
    freqs = t[:, None] * inv_freq
    freqs[:, 0:24:2] = h[:, None] * inv_freq[0:24:2]
    freqs[:, 1:24:2] = w[:, None] * inv_freq[1:24:2]
    freqs = torch.cat((freqs, freqs), dim=-1)[None]
    return freqs.cos(), freqs.sin()


def causal_mask(length: int, dtype=torch.float32, device=None) -> torch.Tensor:
    neg = torch.finfo(dtype).min / 4
    return torch.full((length, length), neg, dtype=dtype, device=device).triu_(1)[None, None]


# ---- the conditioning Forge carries: (1 + 256 + T, 3840) per prompt ----
# row 0 is a header (a marker, then T as two base-128 digits, exact in bfloat16), rows 1..256 the caption features
# (the first 2560 columns), the T rows after them the direct context. A negative pass at CFG gets the same shape all
# zero but for the header, as upstream's negative_prompt_embeds = embeds * 0.

MAGIC = 59.0
DIGIT = 128


def pack(caption: torch.Tensor, direct: torch.Tensor) -> torch.Tensor:
    """caption (256, 2560), direct (T, 3840) -> (1 + 256 + T, 3840)."""
    length = direct.shape[0]
    if length >= DIGIT * 256:
        raise ValueError(f"Ming-Image prompt too long ({length} tokens)")
    out = direct.new_zeros((1 + caption.shape[0] + length, CONTEXT_DIM))
    out[0, 0] = MAGIC
    out[0, 1] = length // DIGIT
    out[0, 2] = length % DIGIT
    out[0, 3] = caption.shape[0] // DIGIT
    out[0, 4] = caption.shape[0] % DIGIT
    out[1:1 + caption.shape[0], :caption.shape[1]] = caption.to(out.dtype)
    out[1 + caption.shape[0]:] = direct
    return out


def zeros_like_packed(packed: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(packed)
    out[0] = packed[0]
    return out


def is_packed(context: torch.Tensor) -> bool:
    return context.ndim == 3 and context.shape[1] >= 2 and bool((context[:, 0, 0] == MAGIC).all())


def unpack(context: torch.Tensor, caption_dim: int = CAPTION_DIM):
    """(B, 1 + Q + T, 3840) -> caption (B, Q, caption_dim), direct (B, T, 3840)."""
    if not is_packed(context):
        raise ValueError("Ming-Image needs its own text conditioning: the prompt was encoded by another model")
    header = context[0, 0].float()
    length = int(header[1].round()) * DIGIT + int(header[2].round())
    queries = int(header[3].round()) * DIGIT + int(header[4].round())
    if context.shape[1] != 1 + queries + length:
        raise ValueError("Ming-Image conditioning has a broken header")
    return context[:, 1:1 + queries, :caption_dim], context[:, 1 + queries:]


# ---- sampling ----

def dynamic_mu(latent_height: int, latent_width: int) -> float:
    """Upstream's mu (shift = e^mu) for a latent of this size: image tokens (h/2)(w/2); from 4096 on (1024 x 1024 and
    up) mu is 1.35, below it a line from 0.5 at 256 tokens to 1.15 at 4096."""
    tokens = (latent_height // 2) * (latent_width // 2)
    if tokens >= 4096:
        return 1.35
    m = (1.15 - 0.5) / (4096 - 256)
    return tokens * m + (0.5 - m * 256)


def dynamic_shift(latent_height: int, latent_width: int) -> float:
    return math.exp(dynamic_mu(latent_height, latent_width))


def time_shift(shift: float, sigma: torch.Tensor) -> torch.Tensor:
    return shift * sigma / (1.0 + (shift - 1.0) * sigma)


def schedule(n: int, shift: float) -> torch.Tensor:
    """Upstream's grid for n steps: its pipeline sets the scheduler's sigma_min to 0, so FlowMatchEulerDiscrete gives
    shift(linspace(1, 0, n)) and appends another 0, a last step from 0 to 0 that changes nothing. Forge's samplers
    divide by sigma, so the grid ends at the first 0: the same picture in n - 1 model calls (at least one)."""
    if n < 1:
        raise ValueError("Ming-Image needs at least one step")
    return time_shift(shift, torch.linspace(1.0, 0.0, max(n, 2), dtype=torch.float32))
