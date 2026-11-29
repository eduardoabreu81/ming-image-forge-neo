# Reference for the tests: ComfyUI's BailingMoeV2.freqs_cis position code (Comfy-Org/ComfyUI 5f0d863,
# comfy/text_encoders/ming_image.py), verbatim but for the config attributes. GPL-3.0, as ComfyUI.

import torch


def freqs_cis(seq_len, blocks, device, rope_theta=600000.0, rope_dim=64):
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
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
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, rope_dim, 2, device=device, dtype=torch.float32) / rope_dim))
    freqs = t[:, None] * inv_freq
    freqs[:, 0:24:2] = h[:, None] * inv_freq[0:24:2]
    freqs[:, 1:24:2] = w[:, None] * inv_freq[1:24:2]
    freqs = freqs.unsqueeze(0)
    return torch.cat((freqs, freqs), dim=-1).cos(), freqs.sin(), -freqs.sin()
