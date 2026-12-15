# Ming-Image support for Forge Neo
# The Ming-Image diffusion engine: text-to-image, image-to-image, editing from reference images and (with the
# Design-Layer checkpoint) layer decomposition, following Forge Neo's Qwen-Image engine (the same autoencoder family,
# latents with a frame axis: is_wan).
#
# - The negative pass at CFG > 1 reads the positive conditioning zeroed, as upstream; Forge encodes the negative
#   prompt first, so patches._hook_setup_conds hands the engine the positive prompts beforehand.
# - The autoencoder is RGBA: pictures going in get an opaque alpha, pictures coming out are composited on white;
#   with Transparent background on (the script sets self.transparent) the alpha is kept aside in self.last_alpha.
# - Shift: the "ming" preset's Shift slider when it is shown; hidden (the default), upstream's shift for the size.
#   set_shift returns it, so a newer Forge Neo's infotext shows the shift the engine applied.
# - References, as the SenseNova extension takes them: the img2img picture (setting ming_img2img_reference, on by
#   default; always for Design-Layer) and ImageStitch's images, kept as pictures when Forge "encodes" them. They go
#   into the prompt through the vision tower when it is encoded (part of the text cache key), and into the DiT as clean
#   latent frames at the target size (prepare_references, called by the script right before sampling, shared by the
#   conditional and the unconditional pass). The user's Width x Height is kept (upstream snaps edits to its 1024
#   buckets). Upstream's infer.py has an image-edit task for the Design checkpoints, but its README claims no edit
#   quality for 0.2 Design (the only published edit workflow, Comfy-Org's, is 0.1 Design's).
# - Design-Layer: N + 1 target frames (the composite, then layers 1..N, front to back); each frame is decoded on its
#   own; Forge gets the composite as the picture and the layers wait in self.last_layers for the script.

import inspect
import logging

import torch
import torch.nn.functional as F
from backend import memory_management
from backend.args import dynamic_args
from backend.diffusion_engine.base import ForgeDiffusionEngine, ForgeObjects
from backend.patcher.clip import CLIP
from backend.patcher.unet import UnetPatcher
from backend.patcher.vae import VAE

from . import checkpoints, protocol, settings
from .checkpoints import TE_NAME
from .model import SHIFT, MingImage
from .text_engine import MAX_LENGTH, MingTextEngine, Reference

logger = logging.getLogger("forge_ming")

FORGE_FLAGS = ("kontext", "edit", "qwen21", "klein", "wan", "pid", "anima", "krea2", "moss")
PRESETS = ("ming", "ming-layer")
REFERENCES_PARAM = "Ming references"
LAYER_NEEDS_PICTURE = ("Ming-Image Design-Layer decomposes a picture: put it in img2img (Denoising strength 1); "
                       "txt2img has none")


def _shift_slider_shown() -> bool:
    # a ming or ming-layer preset on screen with its Shift slider shown; with Forge Neo's preset registry, any preset of
    # those architectures, whatever the user named it (presets.py)
    try:
        from . import presets

        return presets.preset_arch() in PRESETS and presets.shift_shown()
    except Exception:
        return False


def _base_takes_size() -> bool:
    # Forge's own set_shift: (shift, width, height) until 2026-12-13, (shift) since then
    kinds = inspect.signature(ForgeDiffusionEngine.set_shift).parameters
    return "width" in kinds or any(x.kind is x.VAR_POSITIONAL for x in kinds.values())


def _check_text_encoder(config, layer: bool) -> None:
    # Design and Design-Layer text encoders have the same keys; only Comfy-Org's file names tell them apart
    name = getattr(config, "ming_text_encoder_file", None)
    if not name:
        return
    if layer and not checkpoints.is_layer_text_encoder(name):
        print(f"[Ming-Image] WARNING: the Design-Layer DiT is loaded with {name}, a Design text encoder: select "
              "ming_image_0.1_ling_mini_2.0_layer_int8_convrot.safetensors (or _layer_bf16) under VAE / Text "
              "Encoder, the layers come out wrong otherwise")
    elif not layer and checkpoints.is_layer_text_encoder(name):
        print(f"[Ming-Image] WARNING: a Design DiT is loaded with {name}, the Design-Layer text encoder: select "
              "ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors (or _w4a8) under VAE / Text Encoder")


class MingImageEngine(ForgeDiffusionEngine):
    matched_guesses = [MingImage]
    # the (width, height) of the sampling pass about to run, until set_shift takes it (pass_size.py)
    ming_pass_size = None

    def __init__(self, estimated_config, huggingface_components):
        super().__init__(estimated_config, huggingface_components)

        clip = CLIP(model_dict={TE_NAME: huggingface_components["text_encoder"]},
                    tokenizer_dict={TE_NAME: huggingface_components["tokenizer"]})

        vae = VAE(model=huggingface_components["vae"], is_wan=True)

        unet = UnetPatcher.from_model(model=huggingface_components["transformer"], diffusers_scheduler=None,
                                      k_predictor=self._get_predictor(), config=estimated_config)

        self.text_engine_ming = MingTextEngine(text_encoder=getattr(clip.cond_stage_model, TE_NAME),
                                               tokenizer=getattr(clip.tokenizer, TE_NAME))

        self.forge_objects = ForgeObjects(unet=unet, clip=clip, vae=vae, clipvision=None)
        self.forge_objects_original = self.forge_objects.shallow_copy()
        self.forge_objects_after_applying_lora = self.forge_objects.shallow_copy()

        self.is_wan = True
        self.use_shift = True
        self.is_ming_image = True
        # Design-Layer: learned padding (pad tokens in the DiT), several frames
        self.is_layer = bool(estimated_config.unet_config.get("pad_tokens_multiple"))
        self.positive_prompts: list[str] = []
        # Transparent background: set by the script for each generation; the alpha of the last decoded batch
        self.transparent = False
        self.last_alpha: torch.Tensor | None = None
        # Design-Layer: the layers of the last decoded batch, (B, N, 4, H, W) in [-1, 1] on the CPU
        self.last_layers: torch.Tensor | None = None
        # whether the img2img picture is a reference, set by the script for each generation (begin)
        self.read_init = False
        self._dit_references_key = None
        for flag in FORGE_FLAGS:
            if hasattr(dynamic_args, flag):
                setattr(dynamic_args, flag, False)
        _check_text_encoder(estimated_config, self.is_layer)

    # ---- per generation ----

    def begin(self, img2img: bool) -> None:
        """Called by the script before Forge encodes anything: forget the last generation's img2img picture and
        DiT references; ImageStitch's images (self.ref_latents) are ImageStitch's to keep or clear."""
        self.ini_latent = None
        self.read_init = bool(img2img) and (self.is_layer or settings.reference_input())
        self.last_layers = None
        self._set_dit_references([], None)

    def references(self) -> list[Reference]:
        pictures = [self.ini_latent] if self.ini_latent is not None else []
        if not self.is_layer:  # Design-Layer reads one picture, the one it decomposes
            pictures += list(self.ref_latents)
        return [p if isinstance(p, Reference) else Reference(p) for p in pictures]

    def _set_dit_references(self, latents: list[torch.Tensor], key) -> None:
        self.forge_objects.unet.model.diffusion_model.ming_references = latents
        self._dit_references_key = key

    @torch.inference_mode()
    def prepare_references(self, height: int, width: int) -> int:
        """The references as clean DiT frames: each picture resized to the target (bilinear, as upstream's processor)
        and encoded like an img2img picture (RGBA with an opaque alpha, the distribution's mode, x 8.0064)."""
        references = self.references()
        if self.is_layer and not references:
            raise RuntimeError(LAYER_NEEDS_PICTURE)
        key = (tuple(r.key for r in references), height, width)
        if key != self._dit_references_key:
            latents = []
            for reference in references:
                picture = F.interpolate(reference.pixels, size=(height, width), mode="bilinear", align_corners=False,
                                        antialias=True).clamp(-1.0, 1.0)
                latents.append(self._encode_first_stage(picture).float().cpu())
            self._set_dit_references(latents, key)
        return len(references)

    # ---- Forge's engine ----

    def set_shift(self, shift: float, width: int = 0, height: int = 0, *args, **kwargs):
        """Forge calls this before each sampling pass (Hires fix too); until 2026-12-13 with the pass's size, since then
        without it, and pass_size.py has left it here. Returns the shift applied: a newer Forge Neo writes Shift / Hires
        Shift in the infotext from it, so the infotext shows upstream's shift for the size when the slider is hidden, as
        the engine samples; an older one writes the slider's value."""
        handed, self.ming_pass_size = self.ming_pass_size, None
        if not (width and height):
            width, height = handed or (0, 0)
        if not _shift_slider_shown() or not shift or shift <= 0:
            if width and height:
                shift = protocol.dynamic_shift(height // 8, width // 8)
            else:
                shift = SHIFT
        # Forge's own returns what it applied, None without use_shift; before its presets rewrite it returned nothing
        applied = super().set_shift(shift, width, height) if _base_takes_size() else super().set_shift(shift)
        if applied is None and self.use_shift:
            applied = shift
        return applied

    def _compute_dtype(self, device) -> torch.dtype:
        return torch.bfloat16 if memory_management.should_use_bf16(device) else torch.float32

    @torch.inference_mode()
    def get_learned_conditioning(self, prompt):
        memory_management.load_model_gpu(self.forge_objects.clip.patcher)
        device = self.forge_objects.clip.patcher.load_device
        dtype = self._compute_dtype(device)
        engine = self.text_engine_ming
        references = self.references()
        if self.is_layer and not references:
            raise RuntimeError(LAYER_NEEDS_PICTURE)
        if getattr(prompt, "is_negative_prompt", False):
            positives = self.positive_prompts or [""]
            return [engine.negative(line, positives[min(i, len(positives) - 1)], device, dtype, references)
                    for i, line in enumerate(prompt)]
        if references and isinstance(getattr(dynamic_args, "last_extra_generation_params", None), dict):
            dynamic_args.last_extra_generation_params[REFERENCES_PARAM] = len(references)
        return [engine.encode(line, device, dtype, references) for line in prompt]

    @torch.inference_mode()
    def encode_first_stage(self, x: torch.Tensor, *, multiple: int = -1):
        # a picture Forge encodes may be a reference: ImageStitch's (only kept, no latent needed), or the img2img one
        # when the script said so (begin); newer Forge's own reference handling (multiple) is not used
        if dynamic_args.is_referencing:
            if not self.is_layer:
                self.ref_latents.append(Reference(x[:1]))
            return None
        if self.read_init:
            self.ini_latent = Reference(x[:1])
        return self._encode_first_stage(x)

    def _encode_first_stage(self, x: torch.Tensor):
        # one picture at a time (a batch would become a video), RGBA: an opaque alpha channel for RGB pictures
        vae = self.forge_objects.vae
        samples = []
        for i in range(x.shape[0]):
            picture = x[i:i + 1]
            if picture.shape[1] == 3 and getattr(vae, "output_channels", 3) == 4:
                picture = torch.cat((picture, torch.ones_like(picture[:, :1])), dim=1)
            sample = vae.encode(picture.movedim(1, -1).mul(0.5).add(0.5))
            samples.append(vae.first_stage_model.process_in(sample))
        return torch.cat(samples, dim=0).to(x)

    @torch.inference_mode()
    def decode_first_stage(self, x: torch.Tensor):
        frames = x.shape[2] if x.ndim == 5 else 1
        if frames > 1:
            # each frame decoded on its own, as upstream: a frame axis would be time to the video autoencoder
            batch = x.shape[0]
            flat = x.movedim(2, 1).reshape(batch * frames, x.shape[1], 1, *x.shape[-2:])
            decoded = super().decode_first_stage(flat)  # (B * F, 1, C, H, W)
            decoded = decoded.reshape(batch, frames, *decoded.shape[2:])
            self.last_layers = decoded[:, 1:].float().cpu() if self.is_layer else None
            sample = decoded[:, :1]
        else:
            sample = super().decode_first_stage(x)
        channel = 2 if sample.ndim == 5 else 1
        self.last_alpha = None
        if sample.shape[channel] == 4:
            rgb, alpha = sample.split((3, 1), dim=channel)
            alpha = (alpha * 0.5 + 0.5).clamp(0.0, 1.0)
            if self.transparent:
                # the colours as decoded, and the alpha kept aside for the script to attach (alpha.attach)
                self.last_alpha = alpha.reshape(alpha.shape[0], 1, *alpha.shape[-2:]).float().cpu()
                return rgb
            # on white: [-1, 1] colours, 1 = white
            sample = rgb * alpha + (1.0 - alpha)
        return sample

    @torch.inference_mode()
    def get_prompt_lengths_on_ui(self, prompt: str) -> tuple[int, int]:
        return self.text_engine_ming.count(prompt), MAX_LENGTH
