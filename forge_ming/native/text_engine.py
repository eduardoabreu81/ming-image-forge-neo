# Ming-Image support for Forge Neo
# Prompts -> Ming-Image conditionings: the prompt in upstream's chat template (protocol.TEMPLATE), through the Ling
# text encoder, packed as protocol.pack lays it out, one (1 + 256 + T, 3840) tensor per prompt, on the CPU.
#
# Upstream has no negative prompt: its CFG pass reads the positive conditioning zeroed (embeds * 0), so an empty
# negative prompt becomes that; a typed one is encoded like a positive prompt (a Forge extra, not upstream's).
#
# Reference pictures (editing, Design-Layer's input) lead the user's text as image blocks; each comes with a key (a
# hash of its pixels), part of the cache key.

import hashlib

import torch

from . import alpha, protocol
from .layout import restore_layout_json

MAX_LENGTH = 8192


class Reference:
    """A reference picture, (1, 3, H, W) in [-1, 1] on the CPU, and a key of its pixels."""

    def __init__(self, pixels: torch.Tensor):
        self.pixels = pixels[:1, :3].detach().float().cpu().contiguous()
        self.key = hashlib.sha1(self.pixels.numpy().tobytes()).hexdigest()[:16] + str(tuple(self.pixels.shape))


class MingTextEngine:
    def __init__(self, text_encoder, tokenizer):
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self.cache: dict[tuple, torch.Tensor] = {}

    def ids(self, text: str, references: int = 0) -> list[int]:
        # surrounding whitespace is dropped, so the spaces a removed LoRA tag leaves behind do not change the prompt;
        # a Figma-style JSON prompt whose braces sd-dynamic-prompts stripped gets them back (layout.py), also after
        # upstream's transparency phrase
        text = text.strip()
        phrase, body = alpha.split(text)
        restored = restore_layout_json(body.strip())
        if restored != body.strip():
            text = alpha.join(phrase, restored)
        return list(self.tokenizer.encode(protocol.prompt_text(text, references), add_special_tokens=False))

    def count(self, text: str) -> int:
        return len(self.ids(text)) - 1 + protocol.QUERY_TOKENS

    @torch.inference_mode()
    def encode(self, text: str, device, dtype, references: list[Reference] = ()) -> torch.Tensor:
        key = (text, tuple(r.key for r in references))
        if key not in self.cache:
            if len(self.cache) > 16:
                self.cache.clear()
            caption, direct = self.text_encoder.encode(self.ids(text, len(references)), device, dtype,
                                                       pictures=[r.pixels for r in references])
            self.cache[key] = protocol.pack(caption.float(), direct.float()).to(dtype).cpu()
        return self.cache[key]

    def negative(self, text: str, positive: str, device, dtype, references: list[Reference] = ()) -> torch.Tensor:
        if text.strip():
            return self.encode(text, device, dtype, references)
        return protocol.zeros_like_packed(self.encode(positive, device, dtype, references))
