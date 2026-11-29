# Ming-Image support for Forge Neo
# The Ming-Image DiT: Forge Neo's NextDiT (Z-Image) with Ming-Image's differences, following ComfyUI's NextDiT
# paths for image_model "ming_image" (comfy/ldm/lumina/model.py, see native/__init__.py) and upstream's
# diffusion/transformer.py:
# - the caption is the 256 query tokens through cap_embedder, followed by the direct context (already 3840 wide);
# - Design ("zero_masked" padding): no pad tokens, the caption length is rounded up to a multiple of 32 only where the
#   image's positions start (the padded zeros would be masked out);
# - Design-Layer ("learned" padding): the caption and the image tokens are padded to multiples of 32 with the learned
#   cap_pad_token / x_pad_token (Forge's NextDiT holds them when pad_tokens_multiple is set), attended like the rest;
#   pad image tokens sit at position (0, 0, 0);
# - latents carry a frame axis (B, 16, F, H, W): one frame for Design, the composite and the layers for Design-Layer,
#   frame f at time position ceil32(caption) + 1 + f;
# - reference images (editing, the picture Design-Layer decomposes) are clean latent frames after the target frames,
#   at ceil32(caption) + 1 + F + j, with the same timestep embedding (upstream has a single adaLN input); their outputs
#   are dropped. The engine sets them per generation (ming_references), for the conditional and the unconditional
#   pass alike, as upstream keeps them for its zeroed negative.
# The forward is a mixin (MingForward) on Forge's class (dit_class), so the blocks, attention, RoPE and quantized
# layers are Forge's own; the CPU tests run it on stand-in modules.

import torch
import torch.nn.functional as F

from . import protocol


def caption_positions(length: int, batch: int, device) -> torch.Tensor:
    ids = torch.zeros(batch, length, 3, dtype=torch.float32, device=device)
    ids[:, :, 0] = torch.arange(length, dtype=torch.float32, device=device) + 1.0
    return ids


def image_positions(caption_length: int, rows: int, columns: int, batch: int, device, frame: int = 0) -> torch.Tensor:
    """Positions of one frame's tokens: time ceil32(caption) + 1 + frame, then the patch row and column."""
    ids = torch.zeros(batch, rows * columns, 3, dtype=torch.float32, device=device)
    ids[:, :, 0] = protocol.padded(caption_length) + 1 + frame
    ids[:, :, 1] = torch.arange(rows, dtype=torch.float32, device=device).view(-1, 1).repeat(1, columns).flatten()
    ids[:, :, 2] = torch.arange(columns, dtype=torch.float32, device=device).view(1, -1).repeat(rows, 1).flatten()
    return ids


def pad_to_patch(x: torch.Tensor, patch: int) -> torch.Tensor:
    """(B, C, H, W) padded circularly to multiples of the patch size, as ComfyUI's common_dit.pad_to_patch_size."""
    pad_h, pad_w = (-x.shape[-2]) % patch, (-x.shape[-1]) % patch
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="circular")
    return x


def patchify(x: torch.Tensor, patch: int) -> tuple[torch.Tensor, int, int]:
    """(B, C, H, W) -> (B, rows * columns, patch * patch * C) in Forge's / ComfyUI's patch order, rows, columns."""
    x = pad_to_patch(x, patch)
    batch, channels, height, width = x.shape
    rows, columns = height // patch, width // patch
    tokens = x.reshape(batch, channels, rows, patch, columns, patch).permute(0, 2, 4, 3, 5, 1).flatten(3).flatten(1, 2)
    return tokens, rows, columns


def unpatchify(tokens: torch.Tensor, frames: int, rows: int, columns: int, patch: int, channels: int) -> torch.Tensor:
    """(B, frames * rows * columns, patch * patch * C) -> (B, C, frames, rows * patch, columns * patch)."""
    batch = tokens.shape[0]
    out = tokens.reshape(batch, frames, rows, columns, patch, patch, channels).permute(0, 6, 1, 2, 4, 3, 5)
    return out.reshape(batch, channels, frames, rows * patch, columns * patch)


def pad_tokens(tokens: torch.Tensor, token: torch.Tensor, multiple: int) -> tuple[torch.Tensor, int]:
    """(B, L, D) followed by copies of a learned (1, D) token up to a multiple of `multiple`; how many were added."""
    extra = (-tokens.shape[1]) % multiple
    if extra:
        fill = token.to(device=tokens.device, dtype=tokens.dtype).reshape(1, 1, -1).expand(tokens.shape[0], extra, -1)
        tokens = torch.cat((tokens, fill), dim=1)
    return tokens, extra


class MingForward:
    """Ming-Image's forward over a NextDiT's modules (patch_size, x_embedder, cap_embedder, t_embedder, time_scale,
    rope_embedder, context_refiner, noise_refiner, layers, final_layer, out_channels, and for Design-Layer
    pad_tokens_multiple with cap_pad_token / x_pad_token)."""

    ming_references: list = []  # per generation: reference latents, each (1, 16, 1, h, w) or (1, 16, h, w)

    def forward(self, x, timesteps, context, num_tokens=None, attention_mask=None, transformer_options={}, **kwargs):
        has_frames = x.ndim == 5
        if not has_frames:
            x = x[:, :, None]
        batch, _, frames, height, width = x.shape
        multiple = getattr(self, "pad_tokens_multiple", None)
        if frames > 1 and multiple is None:
            raise ValueError("Ming-Image Design makes one frame (the layers are Ming-Image Design-Layer's)")
        caption, direct = protocol.unpack(context, self.cap_embedder[1].in_features)
        if caption.shape[0] != batch:
            repeat = batch // caption.shape[0]
            caption, direct = caption.repeat_interleave(repeat, 0), direct.repeat_interleave(repeat, 0)

        dtype, device, p = x.dtype, x.device, self.patch_size
        t = self.t_embedder((1.0 - timesteps) * self.time_scale, dtype=dtype)
        cap = torch.cat((self.cap_embedder(caption.to(dtype)), direct.to(dtype)), dim=1)
        caption_length = cap.shape[1]
        if multiple is not None:
            cap, _ = pad_tokens(cap, self.cap_pad_token, multiple)

        # the target frames, then the clean reference frames
        tokens, positions = [], []
        rows = columns = 0
        for f in range(frames):
            frame, rows, columns = patchify(x[:, :, f], p)
            tokens.append(frame)
            positions.append(image_positions(caption_length, rows, columns, batch, device, frame=f))
        target = frames * rows * columns
        for j, reference in enumerate(self.ming_references or []):
            reference = reference.to(device=device, dtype=dtype)
            if reference.ndim == 5:
                reference = reference[:, :, 0]
            frame, ref_rows, ref_columns = patchify(reference, p)
            tokens.append(frame[:1].expand(batch, -1, -1))
            positions.append(image_positions(caption_length, ref_rows, ref_columns, batch, device, frame=frames + j))
        img = self.x_embedder(torch.cat(tokens, dim=1))
        img_ids = torch.cat(positions, dim=1)
        if multiple is not None:
            img, extra = pad_tokens(img, self.x_pad_token, multiple)
            img_ids = F.pad(img_ids, (0, 0, 0, extra))

        cap_ids = caption_positions(cap.shape[1], batch, device)
        # float32, as ComfyUI hands it to comfy_kitchen's rms_rope (Forge's own NextDiT casts it to the compute dtype)
        freqs = self.rope_embedder(torch.cat((cap_ids, img_ids), dim=1)).movedim(1, 2)
        cap_freqs, img_freqs = freqs[:, :cap.shape[1]], freqs[:, cap.shape[1]:]

        for layer in self.context_refiner:
            cap = layer(cap, None, cap_freqs, transformer_options=transformer_options)
        for layer in self.noise_refiner:
            img = layer(img, None, img_freqs, t, transformer_options=transformer_options)

        joint = torch.cat((cap, img), dim=1)
        for index, layer in enumerate(self.layers):
            transformer_options["block_index"] = index
            joint = layer(joint, None, freqs, t, transformer_options=transformer_options)
        joint = self.final_layer(joint, t)

        out = joint[:, cap.shape[1]:cap.shape[1] + target]
        out = unpatchify(out, frames, rows, columns, p, self.out_channels)[..., :height, :width]
        out = -out
        return out if has_frames else out[:, :, 0]


def dit_class():
    from backend.nn.lumina import NextDiT

    class MingNextDiT(MingForward, NextDiT):
        def __init__(self, image_model=None, **kwargs):
            # pad_tokens_multiple only for Design-Layer (checkpoints.detect): Forge's NextDiT then holds the pad tokens
            super().__init__(**kwargs)
            self.ming_references = []

    return MingNextDiT
