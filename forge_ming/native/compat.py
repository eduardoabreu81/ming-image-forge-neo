# Ming-Image support for Forge Neo
# Checks that the installed Forge Neo has every piece the Ming-Image backend builds on, before anything is patched.
# Same mechanism as the MOSS-Image extension's compat.py.

import importlib
import inspect

# what the backend imports or patches, by module; an older (or newer) Forge Neo misses some of these. The UI presets
# are not here: presets.py adapts to either preset system of Forge Neo, and without one the model still works
REQUIRED = {
    "backend.args": ("dynamic_args",),
    "backend.nn.llm.qwen_vl": ("Qwen2VLVisionTransformer", "process_qwen2vl_images"),
    "backend.memory_management": ("load_model_gpu", "should_use_bf16", "text_encoder_dtype", "text_encoder_device"),
    "backend.loader": ("load_huggingface_component", "possible_models", "replace_state_dict", "load_torch_file"),
    "backend.nn.lumina": ("NextDiT", "JointTransformerBlock", "FinalLayer"),
    "backend.nn.llm.llama": ("Qwen3_06B",),
    "backend.diffusion_engine.base": ("ForgeDiffusionEngine", "ForgeObjects"),
    "backend.patcher.clip": ("CLIP",),
    "backend.patcher.unet": ("UnetPatcher",),
    "backend.patcher.vae": ("VAE",),
    "backend.sampling.condition": ("ConditionCrossAttn",),
    "modules.processing": ("StableDiffusionProcessing", "StableDiffusionProcessingTxt2Img",
                           "StableDiffusionProcessingImg2Img"),
    "modules.rng": ("ImageRNG",),
    "modules.images": ("save_image",),
    "modules.options": ("OptionInfo",),
    "modules.sd_samplers_common": ("samples_to_images_tensor",),
    "modules.sd_schedulers": ("Scheduler", "all_schedulers", "schedulers", "schedulers_map"),
    "huggingface_guess.detection": ("detect_unet_config",),
    "huggingface_guess.model_list": ("models", "BASE", "ModelType"),
    "huggingface_guess.latent": ("LatentFormat",),
}

# ImageStitch's references and the img2img picture reach the engine through these (dynamic_args is a class)
DYNAMIC_ARGS = ("is_referencing", "can_reference", "last_extra_generation_params")
# the Design-Layer noise for all its frames replaces Forge's through this img2img attribute
IMG2IMG_ATTRIBUTES = ("modified_noise", "init_latent")

# the DiT goes through the Z-Image branch of the loader, the text encoder through the Qwen3 one (which must still pick
# its Qwen3-0.6B class by name, inside the call, and read the text encoder dtype at call time), the autoencoder through
# the Qwen-Image one
LOADER_BRANCHES = ("ZImageTransformer2DModel", "Qwen3Model", "AutoencoderKLQwenImage")
LOADER_SOURCE = ("from backend.nn.llm.llama import Qwen3_06B as QTE", "from backend.nn.lumina import NextDiT",
                 "memory_management.text_encoder_dtype()")


def check() -> list[str]:
    problems: list[str] = []

    for module_name, names in REQUIRED.items():
        try:
            module = importlib.import_module(module_name)
        except Exception as e:
            problems.append(f"{module_name} could not be imported ({type(e).__name__}: {e})")
            continue
        missing = [n for n in names if not hasattr(module, n)]
        if missing:
            problems.append(f"{module_name} is missing {', '.join(missing)}")

    if not problems:
        from backend import loader
        from backend.args import dynamic_args

        problems += loader_problems(loader)
        missing = [n for n in DYNAMIC_ARGS if not hasattr(dynamic_args, n)]
        if missing:
            problems.append(f"backend.args.dynamic_args is missing {', '.join(missing)}")
        problems += img2img_problems()

    return problems


def loader_problems(loader) -> list[str]:
    problems: list[str] = []
    # the whole module, not load_huggingface_component: another extension that loaded first (MOSS-Image, SenseNova, ...)
    # has already put its own wrapper there, and a wrapper's source holds none of Forge's branches
    source = inspect.getsource(loader)
    missing = [b for b in LOADER_BRANCHES if f'"{b}"' not in source]
    if missing:
        problems.append(f"the model loader has no {', '.join(missing)} branch")
    missing = [s for s in LOADER_SOURCE if s not in source]
    if missing:
        problems.append(f"the model loader no longer does {'; '.join(missing)}")
    return problems


def img2img_problems() -> list[str]:
    import dataclasses

    from modules import processing

    cls = processing.StableDiffusionProcessingImg2Img
    names = {f.name for f in dataclasses.fields(cls)} if dataclasses.is_dataclass(cls) else set(vars(cls))
    source = ""
    try:
        source = inspect.getsource(cls.sample)
    except (OSError, TypeError):
        pass
    missing = [n for n in IMG2IMG_ATTRIBUTES if n not in names and f"self.{n}" not in source]
    return [f"img2img no longer has {', '.join(missing)}"] if missing else []


def report(problems: list[str]) -> None:
    print("[Ming-Image] this Forge Neo is too old or too new for the extension, so it stays disabled "
          "(Forge Neo itself keeps working as usual):")
    for problem in problems:
        print(f"          {problem}")
