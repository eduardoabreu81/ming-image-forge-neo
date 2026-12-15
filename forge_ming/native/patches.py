# Ming-Image support for Forge Neo
# Runtime hooks into Forge Neo's loader, sampler and processing. Every hook hands anything that is not Ming-Image to
# the original function untouched; Forge Neo itself stays unchanged. Follows the MOSS-Image and SenseNova extensions.

import functools
import logging
import os
import sys

import torch
from backend import loader, memory_management
from huggingface_guess import detection, model_list

from . import checkpoints, model, protocol, settings
from .engine import MingImageEngine
from .ling import MingTextEncoder
from .transformer import dit_class

logger = logging.getLogger("forge_ming")

TRANSFORMER_CLASS = "MingImageTransformer2DModel"
TEXT_ENCODER_CLASS = "MingTextEncoder"

_applied = False


def is_ming(sd_model=None) -> bool:
    if sd_model is None:
        from modules import shared

        sd_model = getattr(shared, "sd_model", None)
    return bool(getattr(sd_model, "is_ming_image", False))


def _hook_detection() -> None:
    original = detection.detect_unet_config

    def detect_unet_config(state_dict, key_prefix, *args, **kwargs):
        dit_config = model.detect(state_dict, key_prefix)
        if dit_config is not None:
            return dit_config
        return original(state_dict, key_prefix, *args, **kwargs)

    detection.detect_unet_config = detect_unet_config


def _hook_metadata() -> None:
    # detection only gets the state dict; Design-Layer and Z-Image differ only by the file's metadata ("ming_image",
    # Comfy-Org's repacks): the loader's reads are watched and the last metadata is kept for model.detect
    original = loader.load_torch_file

    @functools.wraps(original)
    def load_torch_file(*args, **kwargs):
        out = original(*args, **kwargs)
        if kwargs.get("return_metadata") and isinstance(out, tuple) and len(out) == 2:
            model.last_metadata = out[1] if isinstance(out[1], dict) else None
        return out

    loader.load_torch_file = load_torch_file


def _text_encoder_dtype() -> torch.dtype:
    # Forge's default text encoder dtype is float16 (unless set from the command line): bfloat16 storage where the GPU
    # has it, as upstream runs. A quantized file keeps its own storage either way
    from backend import args

    for flag, dtype in (("fp16_text_enc", torch.float16), ("bf16_text_enc", torch.bfloat16),
                        ("fp32_text_enc", torch.float32)):
        if getattr(args.args, flag, False):
            return dtype
    device = memory_management.text_encoder_device()
    return torch.bfloat16 if memory_management.should_use_bf16(device) else torch.float32


def _hook_components() -> None:
    original = loader.load_huggingface_component

    # wraps leaves __wrapped__ behind, which inspect.getsource follows: the compat checks of the other extensions that
    # read Forge's loader source still reach it through this hook
    @functools.wraps(original)
    def load_huggingface_component(guess, component_name, lib_name, cls_name, repo_path, state_dict):
        if not isinstance(guess, model.MingImage):
            return original(guess, component_name, lib_name, cls_name, repo_path, state_dict)

        if cls_name == TRANSFORMER_CLASS:
            if isinstance(state_dict, dict):
                checkpoints.convert_dit(state_dict)
            # the Z-Image branch builds backend.nn.lumina.NextDiT, imported inside the function: the swap routes the
            # build to Ming-Image's subclass; dtype, quantization and devices are the branch's
            from backend.nn import lumina

            original_dit = lumina.NextDiT
            lumina.NextDiT = dit_class()
            try:
                return original(guess, component_name, lib_name, "ZImageTransformer2DModel", repo_path, state_dict)
            finally:
                lumina.NextDiT = original_dit
        if cls_name == TEXT_ENCODER_CLASS:
            # the Qwen3 branch: the embedded config's hidden size (2048) makes it import Qwen3_06B inside the call
            from backend.nn.llm import llama

            state_dict = checkpoints.prepare_text_encoder(state_dict)
            original_class = llama.Qwen3_06B
            original_dtype = memory_management.text_encoder_dtype
            llama.Qwen3_06B = MingTextEncoder
            memory_management.text_encoder_dtype = lambda *a, **k: _text_encoder_dtype()
            try:
                return original(guess, component_name, lib_name, "Qwen3Model", repo_path, state_dict)
            finally:
                llama.Qwen3_06B = original_class
                memory_management.text_encoder_dtype = original_dtype
        if cls_name == "AutoencoderKLQwenImage":
            checkpoints.check_vae(state_dict)

        return original(guess, component_name, lib_name, cls_name, repo_path, state_dict)

    loader.load_huggingface_component = load_huggingface_component


def _hook_additional_files() -> None:
    # Forge sorts the files selected under VAE / Text Encoder by their keys and knows no Ling: a Ling file goes where
    # the Ming-Image guess looks for its text encoder (model.clip_target); the autoencoder is Forge's own branch
    original = loader.replace_state_dict

    def replace_state_dict(sd, asd, *rest):
        # Forge Neo calls (sd, asd, guess, path), and (sd, asd, metadata, guess, path) since its GGUF update
        guess = rest[-2]
        if isinstance(guess, model.MingImage) and checkpoints.text_encoder_prefix(asd) is not None:
            # Design and Design-Layer text encoders have the same keys: the engine checks the name against the DiT
            guess.ming_text_encoder_file = os.path.basename(str(rest[-1]))
            prefix = f"{guess.text_encoder_key_prefix[0]}{checkpoints.TE_NAME}.transformer."
            for key in [k for k in sd if k.startswith(prefix)]:
                del sd[key]
            sd.update({f"{prefix}{k}": v for k, v in asd.items()})
            return sd
        return original(sd, asd, *rest)

    loader.replace_state_dict = replace_state_dict


def _hook_setup_conds() -> None:
    # upstream's CFG negative is the positive conditioning zeroed: the engine needs the positive prompts when Forge
    # encodes the negative ones, which it does first
    from modules import processing

    def wrap(cls, name, attribute):
        original = getattr(cls, name, None)
        if original is None or getattr(original, "_ming_image", False):
            return

        @functools.wraps(original)
        def method(self, *args, **kwargs):
            if is_ming(getattr(self, "sd_model", None)):
                _recover_layouts(self, attribute)
                self.sd_model.positive_prompts = list(getattr(self, attribute, None) or [])
            return original(self, *args, **kwargs)

        method._ming_image = True
        setattr(cls, name, method)

    wrap(processing.StableDiffusionProcessing, "setup_conds", "prompts")
    wrap(processing.StableDiffusionProcessingTxt2Img, "calculate_hr_conds", "hr_prompts")


def _recover_layouts(p, attribute: str) -> None:
    # layers JSON cut at its "#" comments (the hex colors) by Forge's comments or sd-dynamic-prompts: as written instead
    # (alpha.recover_layout)
    from .alpha import recover_layout

    prompts = getattr(p, attribute, None)
    written = getattr(p, "hr_prompt" if attribute == "hr_prompts" else "prompt", None)
    if not isinstance(prompts, list) or not prompts:
        return
    sources = written if isinstance(written, list) else [written] * len(prompts)
    fixed = [recover_layout(sources[min(i, len(sources) - 1)], text) for i, text in enumerate(prompts)]
    if fixed != prompts:
        setattr(p, attribute, fixed)
        print("[Ming-Image] layers JSON taken as written: its # colors had been cut as prompt comments")


def _hook_cond_concat() -> None:
    from backend.sampling.condition import ConditionCrossAttn

    original = ConditionCrossAttn.can_concat

    def can_concat(self, other):
        if self.cond.shape != other.cond.shape and is_ming():
            return False
        return original(self, other)

    ConditionCrossAttn.can_concat = can_concat


def _hook_can_reference() -> None:
    # ImageStitch (Forge's built-in multi-image input) only hands its images to the models dynamic_args.can_reference
    # names; Ming-Image takes references too (as the SenseNova extension does)
    from backend.args import dynamic_args

    original = getattr(dynamic_args, "can_reference", None)
    if original is None or getattr(original, "_ming_image", False):
        return

    def can_reference():
        return is_ming() or original()

    can_reference._ming_image = True
    dynamic_args.can_reference = can_reference


def _hook_previews() -> None:
    # Design-Layer's latents have several frames; Forge's preview approximations (Approx cheap / NN, TAESD) expect one
    # picture per sample: they see the composite. The full decode goes to the engine, which handles the frames
    from modules import sd_samplers_common

    original = sd_samplers_common.samples_to_images_tensor
    if getattr(original, "_ming_image", False):
        return

    @functools.wraps(original)
    def samples_to_images_tensor(sample, approximation=None, model=None):
        if (approximation not in (None, 0) and isinstance(sample, torch.Tensor) and sample.ndim == 5
                and sample.shape[2] > 1 and is_ming(model)):
            sample = sample[:, :, :1]
        return original(sample, approximation, model)

    samples_to_images_tensor._ming_image = True
    for module in list(sys.modules.values()):
        if getattr(module, "samples_to_images_tensor", None) is original:
            try:
                setattr(module, "samples_to_images_tensor", samples_to_images_tensor)
            except Exception:
                pass


def _sigmas(n, sigma_min=None, sigma_max=None, inner_model=None, device="cpu", **kwargs):
    from modules import shared

    try:
        shift = float(shared.sd_model.forge_objects.unet.model.predictor.shift)
    except Exception:
        shift = model.SHIFT
    return protocol.schedule(n, shift).to(device)


def _register_scheduler() -> None:
    from modules import sd_schedulers, shared

    if "Ming" in sd_schedulers.schedulers_map:
        return
    entry = sd_schedulers.Scheduler("ming", "Ming", _sigmas, aliases=["Ming-Image", "ming_image"])
    sd_schedulers.all_schedulers.append(entry)
    if entry.label not in shared.opts.hide_schedulers:
        sd_schedulers.schedulers.append(entry)
    sd_schedulers.schedulers_map.update({entry.name: entry, entry.label: entry,
                                         **{alias: entry for alias in (entry.aliases or [])}})


def _hook_pass_size() -> None:
    from modules import processing

    from . import pass_size

    pass_size.hook(processing)


def apply() -> None:
    global _applied
    if _applied:
        return

    _hook_metadata()
    _hook_detection()
    if model.MingImage not in model_list.models:
        model_list.models.append(model.MingImage)
    if MingImageEngine not in loader.possible_models:
        loader.possible_models = (*loader.possible_models, MingImageEngine)
    _hook_components()
    _hook_additional_files()
    _hook_setup_conds()
    _hook_cond_concat()
    _hook_can_reference()
    _hook_pass_size()
    try:
        _hook_previews()
    except Exception as e:
        # sampling still works; only the previews of a Design-Layer generation may fail
        logger.warning(f"[Ming-Image] could not hook the previews: {e}")
    try:
        settings.register()
    except Exception as e:
        # the defaults apply: the img2img picture is a reference
        logger.warning(f"[Ming-Image] could not add its settings: {e}")
    try:
        _register_scheduler()
    except Exception as e:
        logger.warning(f"[Ming-Image] could not add the Ming scheduler: {e}")
    try:
        from . import presets

        presets.register()
    except Exception as e:
        logger.warning(f"[Ming-Image] could not add the ming UI preset: {e}")

    _applied = True
    print(f"[Ming-Image] native backend enabled (torch {torch.__version__})")
