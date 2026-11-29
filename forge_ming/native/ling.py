# Ming-Image support for Forge Neo
# Ming-Image's text encoder: Ling-mini-2.0 (BailingMoeV2, "thinker"), the connector (a Qwen2-1.5B-sized
# transformer) and the projections to the DiT. Ported from ComfyUI's comfy/text_encoders/ming_image.py (see
# native/__init__.py). Reference images go through Forge Neo's Qwen2.5-VL vision tower (backend.nn.llm.qwen_vl, the
# same code as ComfyUI's) and Ming-Image's projection to the language model.
#
# Layers are plain torch modules looked up at construction: inside Forge's using_forge_operations the Linear,
# RMSNorm and Embedding layers become Forge operations (dtype, INT8 ConvRot, offload); outside it they stay torch
# modules for the CPU tests. The MoE experts are banks of 256 weight matrices (ComfyUI's MoEExperts layout, a leading
# expert dimension), which no Forge operation holds: ExpertBank keeps them as they are in the file (bfloat16, INT8
# with per-row scales and ConvRot, or W4A8: 4-bit codes on the INT8 grid) and builds one expert's weight at a time.

import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import protocol

# Ling-mini-2.0 (upstream's BailingMoeV2Config)
VOCAB = 157184
HIDDEN = 2048
INTERMEDIATE = 5120
MOE_INTERMEDIATE = 512
LAYERS = 20
HEADS = 16
KV_HEADS = 4
HEAD_DIM = 128
ROPE_DIM = 64
ROPE_THETA = 600000.0
EPS = 1e-6
EXPERTS = 256
TOP_K = 8
GROUPS = 8
TOP_GROUPS = 4
ROUTED_SCALE = 2.5

# the connector (Qwen2: q/k/v with bias, full RoPE, no mask)
C_HIDDEN = 1536
C_INTERMEDIATE = 8960
C_LAYERS = 28
C_HEADS = 12
C_KV_HEADS = 2
C_HEAD_DIM = 128
C_ROPE_THETA = 1000000.0

# the vision tower (upstream's mllm/config.json vision_config: Qwen2.5-VL's, 32 blocks of 1280, merger to 8192) and
# linear_proj (mlp_depth 2: 8192 -> 2048, GELU, 2048 -> 2048)
VISION_HIDDEN = 1280
VISION_INTERMEDIATE = 3456
VISION_HEADS = 16
VISION_LAYERS = 32
VISION_OUT = 8192

CAPTION_DIM = protocol.CAPTION_DIM
CONTEXT_DIM = protocol.CONTEXT_DIM


# ---- ConvRot: the INT8 weights were quantized for inputs rotated by a block Hadamard matrix ----

_HADAMARD: dict = {}


# how the MoE experts compute: "dequant" (ComfyUI's order, the default) or "rotated" (the input rotated once, the INT8
# grid as it is: the same algebra, rounded differently); MING_EXPERT_PATH overrides it, for the parity runs
EXPERT_PATH = os.environ.get("MING_EXPERT_PATH", "dequant")

def hadamard(size: int, device, dtype) -> torch.Tensor:
    """comfy-kitchen's _build_hadamard: the regular Hadamard matrix (Kronecker powers of a 4x4 one), normalized."""
    key = (size, str(device), dtype)
    if key not in _HADAMARD:
        h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float32)
        h = h4
        while h.shape[0] < size:
            h = torch.kron(h, h4)
        if h.shape[0] != size:
            raise ValueError(f"ConvRot group size must be a power of 4, got {size}")
        _HADAMARD[key] = (h / size ** 0.5).to(device=device, dtype=dtype)
    return _HADAMARD[key]


def rotate(x: torch.Tensor, group: int) -> torch.Tensor:
    shape = x.shape
    return (x.reshape(-1, shape[-1] // group, group) @ hadamard(group, x.device, x.dtype)).reshape(shape)


class ExpertBank(nn.Module):
    """E weight matrices (E, out, in), and for INT8 their per-row scales (E, out, 1), as in the file.

    W4A8 (comfy-kitchen's asym_w4a8_int8, Comfy-Org's ..._w4a8 text encoder): 4-bit codes, two per byte (even column
    in the low nibble), (E, out, in / 2); an FP8 scale per group of 16 inputs, weight_s_rel (E, out, in / 16); an FP32
    per-row scale, weight_s_channel (E, out); and a 16-level codebook, weight_codebook (16). A code decodes to the INT8
    grid, round(codebook[code] * s_rel) clamped to +-127, and that grid times s_channel is the ConvRot-rotated weight,
    so each expert runs as the INT8 ones do: rotated input, the INT8 matrix in the compute dtype, the row scale. This is
    ComfyUI's full precision matrix multiplication for this text encoder; the "A8" (INT8 activations) is only a speed
    option of comfy-kitchen's kernels and is not used.
    """

    W4A8 = "asym_w4a8_int8"

    def __init__(self, experts, in_features, out_features):
        super().__init__()
        self.experts, self.in_features, self.out_features = experts, in_features, out_features
        self.register_buffer("weight", torch.empty(0), persistent=True)
        self.register_buffer("weight_scale", None, persistent=True)
        # W4A8 scales and codebook, kept as raw bits (uint8 / int32 views): a module-wide .to(dtype) casts floating
        # buffers, and these must stay FP8 / FP32 for the decode to match comfy-kitchen's
        self.register_buffer("weight_s_rel", None, persistent=True)
        self.register_buffer("weight_s_channel", None, persistent=True)
        self.register_buffer("weight_codebook", None, persistent=True)
        self.convrot = 0  # ConvRot group size, 0 = none
        self.group_size = 0  # W4A8 scale group size, 0 = not W4A8

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                              error_msgs):
        weight = state_dict.pop(f"{prefix}weight", None)
        scale = state_dict.pop(f"{prefix}weight_scale", None)
        s_rel = state_dict.pop(f"{prefix}weight_s_rel", None)
        s_channel = state_dict.pop(f"{prefix}weight_s_channel", None)
        codebook = state_dict.pop(f"{prefix}weight_codebook", None)
        config = state_dict.pop(f"{prefix}comfy_quant", None)
        if weight is None:
            missing_keys.append(f"{prefix}weight")
            return
        conf = {}
        if config is not None:
            conf = json.loads(bytes(config.to(torch.uint8).tolist()).decode("utf-8"))
            if conf.get("format") not in ("int8_tensorwise", self.W4A8):
                error_msgs.append(f"{prefix}: the {conf.get('format')} experts are not supported (INT8, W4A8 or bf16 "
                                  f"only)")
                return
        # ComfyUI also reads these options from a nested "params" object; top-level values come first
        params = conf.get("params") if isinstance(conf.get("params"), dict) else {}

        def option(name, default):
            return conf.get(name, params.get(name, default))

        w4a8 = conf.get("format") == self.W4A8
        packed = self.in_features // 2 if w4a8 else self.in_features
        if tuple(weight.shape) != (self.experts, self.out_features, packed):
            error_msgs.append(f"{prefix}weight is {tuple(weight.shape)}, expected "
                              f"{(self.experts, self.out_features, packed)}")
            return
        if w4a8:
            group = int(option("group_size", 16))
            rows = (self.experts, self.out_features)
            if (s_rel is None or s_channel is None or self.in_features % group
                    or tuple(s_rel.shape) != (*rows, self.in_features // group)
                    or s_channel.numel() != self.experts * self.out_features
                    or (codebook is not None and codebook.numel() != 16)):
                error_msgs.append(f"{prefix}: W4A8 scales missing or of the wrong shape (weight_s_rel "
                                  f"{None if s_rel is None else tuple(s_rel.shape)}, weight_s_channel "
                                  f"{None if s_channel is None else tuple(s_channel.shape)})")
                return
            if s_rel.dtype == torch.uint8:  # FP8 scales saved as raw bytes
                s_rel = s_rel.view(torch.float8_e4m3fn)
            self._buffers["weight_s_rel"] = s_rel.to(torch.float8_e4m3fn).view(torch.uint8)
            self._buffers["weight_s_channel"] = s_channel.float().reshape(rows).contiguous().view(torch.int32)
            self._buffers["weight_codebook"] = (None if codebook is None
                                                else codebook.float().reshape(16).contiguous().view(torch.int32))
            self.group_size = group
            # packed integer formats are always rotated
            self.convrot = int(option("convrot_groupsize", 256))
        else:
            self._buffers["weight_scale"] = scale
            self.convrot = int(option("convrot_groupsize", 256)) if option("convrot", False) else 0
        self._buffers["weight"] = weight

    @staticmethod
    def decode_w4a8(qdata: torch.Tensor, s_rel: torch.Tensor, codebook: torch.Tensor | None,
                    group_size: int) -> torch.Tensor:
        """Packed codes (out, in / 2) -> the INT8 grid (out, in), as comfy-kitchen's eager
        _dequant_int4_grouped_to_int8 does it (bit for bit: FP32 products, round half to even)."""
        rows, k = qdata.shape[0], s_rel.shape[-1] * group_size
        packed = qdata.view(torch.uint8).to(torch.int32)
        codes = torch.empty(rows, k, dtype=torch.int32, device=qdata.device)
        codes[:, 0::2] = packed & 0xF
        codes[:, 1::2] = (packed >> 4) & 0xF
        if codebook is not None:
            values = codebook.to(device=qdata.device, dtype=torch.float32)[codes]
        else:
            values = codes.float() - 8.0  # uniform levels, zero point mid-range
        values = values.view(rows, k // group_size, group_size) * s_rel.float().unsqueeze(-1)
        return values.view(rows, k).round().clamp_(-127, 127).to(torch.int8)

    _cuda_decode = False  # comfy-kitchen's CUDA decode, looked up on first use (None = not available)

    @classmethod
    def _cuda_decoder(cls):
        if cls._cuda_decode is False:
            try:
                # the native kernel is bit-exact with the eager decode (its docstring); optional, private API
                from comfy_kitchen.backends.cuda import _dequant_int4_grouped_to_int8
                cls._cuda_decode = _dequant_int4_grouped_to_int8
            except Exception:
                cls._cuda_decode = None
        return cls._cuda_decode

    def int8_grid(self, expert: int, device) -> torch.Tensor:
        """Expert's W4A8 weight decoded to the INT8 grid (out, in), on device."""
        qdata = self.weight[expert].to(device=device, non_blocking=True)
        s_rel = self.weight_s_rel[expert].to(device=device, non_blocking=True).view(torch.float8_e4m3fn)
        codebook = None if self.weight_codebook is None else self.weight_codebook.to(device).view(torch.float32)
        decode = self._cuda_decoder() if qdata.is_cuda else None
        if decode is not None:
            try:
                return decode(qdata.contiguous(), s_rel.contiguous(), codebook, self.group_size)
            except Exception:
                type(self)._cuda_decode = None  # e.g. an older GPU: the torch decode from now on
        return self.decode_w4a8(qdata, s_rel, codebook, self.group_size)

    def dequantize(self, expert: int, dtype=torch.bfloat16, device="cpu") -> torch.Tensor:
        """Expert's weight (out, in) in the original basis, as comfy-kitchen's dequantize_w4a8_int8_weight (W4A8) or
        dequantize_int8_convrot_weight (INT8) gives it (BailingExperts' default path)."""
        if self.group_size:
            grid = self.int8_grid(expert, device).float()
            scale = self.weight_s_channel[expert].to(device).view(torch.float32)
            rotated = (grid * scale.view(-1, 1)).to(dtype)
        else:
            rotated = self.weight[expert].to(device).float()
            if self.weight_scale is not None:
                rotated = rotated * self.weight_scale[expert].to(device).float().reshape(-1, 1)
            rotated = rotated.to(dtype)
        return rotate(rotated, self.convrot) if self.convrot else rotated  # H is its own inverse

    def linear(self, x: torch.Tensor, expert: int) -> torch.Tensor:
        """x @ W.T, x already rotated when the bank is (convrot)."""
        if self.group_size:
            weight = self.int8_grid(expert, x.device)
            scale = self.weight_s_channel[expert].to(device=x.device).view(torch.float32).to(x.dtype)
            return F.linear(x, weight.to(x.dtype)) * scale
        weight = self.weight[expert].to(device=x.device, non_blocking=True)
        if self.weight_scale is None:
            return F.linear(x, weight.to(x.dtype))
        scale = self.weight_scale[expert].to(device=x.device, dtype=x.dtype).reshape(-1)
        return F.linear(x, weight.to(x.dtype)) * scale


def _rms(dim, eps=EPS):
    return nn.RMSNorm(dim, eps=eps)


def _rotate_half_rope(x, cos, sin):
    # in float32 with float32 tables, back to x's dtype: what ComfyUI's comfy_kitchen.apply_rope_split_half does; a
    # bfloat16 rotation drifts about 1% per layer, which moved the MoE routing and the hidden states measurably
    dtype = x.dtype
    x = x.float()
    first, second = x.chunk(2, dim=-1)
    return (x * cos + torch.cat((-second, first), dim=-1) * sin).to(dtype)


class MLP(nn.Module):
    def __init__(self, hidden, intermediate):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class BailingAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.query_key_value = nn.Linear(HIDDEN, (HEADS + 2 * KV_HEADS) * HEAD_DIM, bias=False)
        self.q_norm = _rms(HEAD_DIM)
        self.k_norm = _rms(HEAD_DIM)
        self.dense = nn.Linear(HEADS * HEAD_DIM, HIDDEN, bias=False)

    def forward(self, x, mask, rope):
        batch, length, _ = x.shape
        qkv = self.query_key_value(x).view(batch, length, -1, HEAD_DIM).transpose(1, 2)
        q, k, v = qkv.split((HEADS, KV_HEADS, KV_HEADS), dim=1)
        q, k = self.q_norm(q), self.k_norm(k)
        cos, sin = (r[:, None].float() for r in rope)
        q = torch.cat((_rotate_half_rope(q[..., :ROPE_DIM], cos, sin), q[..., ROPE_DIM:]), dim=-1)
        k = torch.cat((_rotate_half_rope(k[..., :ROPE_DIM], cos, sin), k[..., ROPE_DIM:]), dim=-1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.to(q.dtype), enable_gqa=True)
        return self.dense(out.transpose(1, 2).reshape(batch, length, -1))


class BailingGate(nn.Module):
    """Sigmoid scores; the expert bias (float32) only steers the choice: the top 4 of 8 groups by the sum of their two
    best scores, then the top 8 experts in them; weights = their scores, normalized, times 2.5."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(HIDDEN, EXPERTS, bias=False)
        self.expert_bias = nn.Parameter(torch.zeros(EXPERTS, dtype=torch.float32), requires_grad=False)

    def forward(self, x):
        scores = torch.sigmoid(self.proj(x.float()).float())
        routing = scores + self.expert_bias.to(device=scores.device, dtype=scores.dtype)
        tokens = routing.shape[0]
        grouped = routing.view(tokens, GROUPS, -1)
        group_idx = torch.topk(grouped.topk(2, dim=-1)[0].sum(dim=-1), k=TOP_GROUPS, dim=-1, sorted=False)[1]
        group_mask = torch.zeros(tokens, GROUPS, dtype=torch.bool, device=x.device).scatter_(1, group_idx, True)
        masked = grouped.masked_fill(~group_mask.unsqueeze(-1), float("-inf")).view(tokens, -1)
        topk_idx = torch.topk(masked, k=TOP_K, dim=-1, sorted=False)[1]
        weight = torch.gather(scores, dim=1, index=topk_idx)
        return topk_idx, weight / (weight.sum(dim=-1, keepdim=True) + 1e-20) * ROUTED_SCALE


class BailingExperts(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = ExpertBank(EXPERTS, HIDDEN, 2 * MOE_INTERMEDIATE)
        self.down_proj = ExpertBank(EXPERTS, MOE_INTERMEDIATE, HIDDEN)

    def forward(self, x, topk_idx, topk_weight):
        """x (N, hidden): each token through its 8 experts, weighted and summed (ComfyUI's moe_experts_forward)."""
        tokens, top_k = topk_idx.shape
        order = torch.argsort(topk_idx.reshape(-1))
        counts = torch.bincount(topk_idx.reshape(-1), minlength=EXPERTS).tolist()
        sorted_x = x[order // top_k]
        if EXPERT_PATH == "dequant":
            return self._dequantized(x, sorted_x, order, counts, topk_idx, topk_weight)
        if self.gate_up_proj.convrot:
            sorted_x = rotate(sorted_x, self.gate_up_proj.convrot)
        weight = topk_weight.reshape(-1)[order].unsqueeze(1).to(x.dtype)
        sorted_out = x.new_empty((sorted_x.shape[0], HIDDEN))
        start = 0
        for expert, n in enumerate(counts):
            if n == 0:
                continue
            gate, up = self.gate_up_proj.linear(sorted_x[start:start + n], expert).chunk(2, dim=-1)
            hidden = F.silu(gate) * up
            if self.down_proj.convrot:
                hidden = rotate(hidden, self.down_proj.convrot)
            sorted_out[start:start + n] = self.down_proj.linear(hidden, expert) * weight[start:start + n]
            start += n
        out = torch.empty_like(sorted_out)
        out[order] = sorted_out
        return out.view(tokens, top_k, -1).sum(dim=1)


    def _dequantized(self, x, sorted_x, order, counts, topk_idx, topk_weight):
        """ComfyUI's order of operations (MoEExperts.bank_resident): each expert's weight dequantized to the input dtype
        in the original basis (comfy-kitchen's dequantize, ExpertBank.dequantize), then a plain matmul with the
        unrotated input. The same algebra as the rotated-input path, rounded the way ComfyUI rounds it: through 19
        MoE layers the routing follows ComfyUI's more closely."""
        tokens, top_k = topk_idx.shape
        weight = topk_weight.reshape(-1)[order].unsqueeze(1).to(x.dtype)
        sorted_out = x.new_empty((sorted_x.shape[0], HIDDEN))
        start = 0
        for expert, n in enumerate(counts):
            if n == 0:
                continue
            gate_up = self.gate_up_proj.dequantize(expert, x.dtype, x.device)
            gate, up = F.linear(sorted_x[start:start + n], gate_up).chunk(2, dim=-1)
            down = self.down_proj.dequantize(expert, x.dtype, x.device)
            sorted_out[start:start + n] = F.linear(F.silu(gate) * up, down) * weight[start:start + n]
            start += n
        out = torch.empty_like(sorted_out)
        out[order] = sorted_out
        return out.view(tokens, top_k, -1).sum(dim=1)


class BailingSparseMoe(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = BailingGate()
        self.image_gate = BailingGate()  # routes the image-block tokens (here, the query tokens)
        self.experts = BailingExperts()
        self.shared_experts = MLP(HIDDEN, MOE_INTERMEDIATE)

    def forward(self, x, image_mask):
        batch, length, hidden = x.shape
        flat = x.reshape(-1, hidden)
        text_idx, text_weight = self.gate(flat)
        image_idx, image_weight = self.image_gate(flat)
        mask = image_mask.reshape(-1, 1)
        out = self.experts(flat, torch.where(mask, image_idx, text_idx), torch.where(mask, image_weight, text_weight))
        return out.view(batch, length, hidden) + self.shared_experts(x)


class BailingDecoderLayer(nn.Module):
    def __init__(self, index):
        super().__init__()
        self.attention = BailingAttention()
        self.input_layernorm = _rms(HIDDEN)
        self.post_attention_layernorm = _rms(HIDDEN)
        self.dense = index == 0  # first_k_dense_replace = 1
        self.mlp = MLP(HIDDEN, INTERMEDIATE) if self.dense else BailingSparseMoe()

    def forward(self, x, mask, rope, image_mask):
        x = x + self.attention(self.input_layernorm(x), mask, rope)
        h = self.post_attention_layernorm(x)
        return x + (self.mlp(h) if self.dense else self.mlp(h, image_mask))


class BailingMoeV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(VOCAB, HIDDEN)
        self.layers = nn.ModuleList(BailingDecoderLayer(i) for i in range(LAYERS))
        self.norm = _rms(HIDDEN)

    def forward(self, x, blocks):
        """x (1, L, hidden) embeddings -> (final hidden state after the norm, the captured states)."""
        length = x.shape[1]
        rope = protocol.ling_rope(length, blocks, ROPE_DIM, ROPE_THETA, device=x.device)
        mask = protocol.causal_mask(length, dtype=x.dtype, device=x.device)
        image_mask = torch.zeros(x.shape[:2], dtype=torch.bool, device=x.device)
        for start, gh, gw in blocks:
            image_mask[:, start:start + gh * gw] = True
        captured = []
        for index, layer in enumerate(self.layers):
            if index in protocol.CAPTURE_LAYERS:
                captured.append(x)
            x = layer(x, mask, rope, image_mask)
        x = self.norm(x)
        captured.append(x)
        return x, captured


class ConnectorAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(C_HIDDEN, C_HEADS * C_HEAD_DIM, bias=True)
        self.k_proj = nn.Linear(C_HIDDEN, C_KV_HEADS * C_HEAD_DIM, bias=True)
        self.v_proj = nn.Linear(C_HIDDEN, C_KV_HEADS * C_HEAD_DIM, bias=True)
        self.o_proj = nn.Linear(C_HEADS * C_HEAD_DIM, C_HIDDEN, bias=False)

    def forward(self, x, rope):
        batch, length, _ = x.shape
        q = self.q_proj(x).view(batch, length, C_HEADS, C_HEAD_DIM).transpose(1, 2)
        k = self.k_proj(x).view(batch, length, C_KV_HEADS, C_HEAD_DIM).transpose(1, 2)
        v = self.v_proj(x).view(batch, length, C_KV_HEADS, C_HEAD_DIM).transpose(1, 2)
        cos, sin = (r[:, None].float() for r in rope)
        q, k = _rotate_half_rope(q, cos, sin), _rotate_half_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
        return self.o_proj(out.transpose(1, 2).reshape(batch, length, -1))


class ConnectorLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = ConnectorAttention()
        self.mlp = MLP(C_HIDDEN, C_INTERMEDIATE)
        self.input_layernorm = _rms(C_HIDDEN)
        self.post_attention_layernorm = _rms(C_HIDDEN)

    def forward(self, x, rope):
        x = x + self.self_attn(self.input_layernorm(x), rope)
        return x + self.mlp(self.post_attention_layernorm(x))


class Connector(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(ConnectorLayer() for _ in range(C_LAYERS))
        self.norm = _rms(C_HIDDEN)

    def forward(self, x):
        positions = torch.arange(x.shape[1], device=x.device, dtype=torch.float32)
        inv_freq = 1.0 / (C_ROPE_THETA ** (torch.arange(0, C_HEAD_DIM, 2, device=x.device, dtype=torch.float32)
                                           / C_HEAD_DIM))
        freqs = positions[:, None] * inv_freq
        freqs = torch.cat((freqs, freqs), dim=-1)[None]
        rope = (freqs.cos(), freqs.sin())
        for layer in self.layers:
            x = layer(x, rope)
        return self.norm(x)


class MingTextEncoder(nn.Module):
    """Forge's "text encoder" for Ming-Image. Module names follow ComfyUI's MingImageEncoder (the file's keys)."""

    def __init__(self, config=None, **kwargs):
        super().__init__()
        self.thinker = BailingMoeV2()
        self.connector = Connector()
        self.query_tokens = nn.Parameter(torch.zeros(protocol.QUERY_TOKENS, HIDDEN), requires_grad=False)
        self.proj_in = nn.Linear(HIDDEN, C_HIDDEN, bias=True)
        self.proj_out = nn.Linear(C_HIDDEN, CAPTION_DIM, bias=True)
        direct = HIDDEN * (len(protocol.CAPTURE_LAYERS) + 1)
        self.proj_directvlm = nn.Sequential(nn.RMSNorm(direct, eps=1e-5), nn.Linear(direct, CONTEXT_DIM, bias=True))
        # reference images: Forge Neo's Qwen2.5-VL vision tower, imported here so that this module stays importable
        # without Forge (the CPU tests, which hand in a stand-in: vision, process_images)
        self.vision = None
        self.process_images = None
        self.vision_reorders = True
        self._qwen_vl = None
        try:
            from backend.nn.llm import qwen_vl
        except ImportError:
            qwen_vl = None
        if qwen_vl is not None:
            self.vision = qwen_vl.Qwen2VLVisionTransformer(hidden_size=VISION_HIDDEN, output_hidden_size=VISION_OUT,
                                                           intermediate_size=VISION_INTERMEDIATE,
                                                           num_heads=VISION_HEADS, num_layers=VISION_LAYERS)
            self.process_images = qwen_vl.process_qwen2vl_images
            self.vision_reorders = _restores_order(qwen_vl.Qwen2VLVisionTransformer)
            self._qwen_vl = qwen_vl
        self.linear_proj = nn.Sequential(nn.Linear(VISION_OUT, HIDDEN, bias=True), nn.GELU(),
                                         nn.Linear(HIDDEN, HIDDEN, bias=True))

    def embed_picture(self, picture: torch.Tensor, device, dtype) -> tuple[torch.Tensor, int, int]:
        """A reference picture ((1, 3, H, W) in [-1, 1]) -> its prompt tokens (rows * columns, hidden), rows, columns.
        Upstream's extract_image_feature: the vision tower at 451584 pixels, linear_proj, then L2-normalized."""
        if self.vision is None or self.process_images is None:
            raise RuntimeError("Ming-Image reference images need Forge Neo's vision tower (backend.nn.llm.qwen_vl)")
        image = picture[:1, :3].float().mul(0.5).add(0.5).clamp(0.0, 1.0).movedim(1, -1)
        pixels, grid = self.process_images(image, min_pixels=protocol.VISION_PIXELS,
                                           max_pixels=protocol.VISION_PIXELS)
        grid = grid.reshape(-1, 3).to(device)
        with _same_dtype_vision_attention(self._qwen_vl):
            feats = self.vision(pixels.to(device=device, dtype=dtype), grid)
        if not self.vision_reorders:
            # the merger's tokens come out in attention-window order; upstream (and HF's Qwen2.5-VL) put them back in
            # raster order, which Forge Neo's copy of the tower leaves out
            window_index, _ = self.vision.get_window_index(grid)
            feats = feats[torch.argsort(window_index.to(feats.device))]
        feats = F.normalize(self.linear_proj(feats.to(dtype)), dim=-1)
        rows, columns = protocol.vision_block(int(grid[0, 1]), int(grid[0, 2]))
        if feats.shape[0] != rows * columns:
            raise RuntimeError(f"the vision tower gave {feats.shape[0]} tokens for a {rows} x {columns} block")
        return feats, rows, columns

    def encode(self, ids: list[int], device, dtype, pictures=()):
        """Prompt ids with one <imagePatch> per reference picture and the query block's last -> caption features
        (256, 2560) and direct context (T, 3840), T the tokens before the query block's <image> (the reference images'
        tokens among them)."""
        positions = protocol.image_patches(ids, len(pictures))
        embed = self.thinker.embed_tokens
        pieces, blocks, length, previous, start = [], [], 0, 0, 0
        for index, position in enumerate(positions):
            text = ids[previous:position]
            if text:
                pieces.append(embed(torch.tensor([text], dtype=torch.long, device=device)).to(dtype))
            length += len(text)
            if index < len(pictures):
                feats, rows, columns = self.embed_picture(pictures[index], device, dtype)
                pieces.append(feats.to(dtype)[None])
                blocks.append((length, rows, columns))
                length += rows * columns
            else:
                start = length
                pieces.append(self.query_tokens.to(device=device, dtype=dtype)[None])
                blocks.append((length, 1, protocol.QUERY_TOKENS))
                length += protocol.QUERY_TOKENS
            previous = position + 1
        if ids[previous:]:
            pieces.append(embed(torch.tensor([ids[previous:]], dtype=torch.long, device=device)).to(dtype))
        x = torch.cat(pieces, dim=1)
        hidden, captured = self.thinker(x, blocks)
        caption = self.proj_out(self.connector(self.proj_in(hidden[:, start:start + protocol.QUERY_TOKENS])))
        direct = self.proj_directvlm(torch.cat([c[:, :start - 1] for c in captured], dim=-1))
        return caption[0], direct[0]


class _same_dtype_vision_attention:
    """Forge Neo's vision RoPE (qwen_vl.apply_rotary_pos_emb_vision) returns the queries and keys in float32 and keeps
    the values in the compute dtype, which scaled_dot_product_attention refuses in bfloat16 (ComfyUI's casts them back).
    For the call only, the tower's attention gets the queries and keys in the values' dtype; restored afterwards."""

    def __init__(self, module):
        self.module = module
        self.original = None

    def __enter__(self):
        original = getattr(self.module, "attention_function", None)
        if original is None:
            return self
        self.original = original

        def attention(q, k, v, *args, **kwargs):
            return original(q.to(v.dtype), k.to(v.dtype), v, *args, **kwargs)

        self.module.attention_function = attention
        return self

    def __exit__(self, *exc):
        if self.original is not None:
            self.module.attention_function = self.original
        return False


def _restores_order(cls) -> bool:
    """Whether the vision tower's forward already puts the merged tokens back in raster order (reverse_indices)."""
    import inspect

    try:
        return "argsort" in inspect.getsource(cls.forward)
    except (OSError, TypeError):
        return False
