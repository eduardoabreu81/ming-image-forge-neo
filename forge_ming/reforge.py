# Ming-Image support — reForge (Panchovix)
# reForge loads and samples Ming-Image on ComfyUI's own code, whose tokenizer already takes reference pictures (the
# vendor's image blocks at the start of the user turn) and whose model turns reference latents into clean reference
# frames (ref_frames). What reForge lacks is a recipe that hands it pictures, so Ming-Image only draws from text there.
# This module adds one (ming_edit) to reForge's recipe system, on by default for the MingImage family: reForge then
# shows its "Reference images" field for the model, and an edit runs as upstream's does: each picture shown to the
# vision encoder as it is, and as a reference frame resized to the result's size (bilinear, antialiased, as upstream's
# processor; the RGBA autoencoder gets an opaque alpha, which ComfyUI's VAE adds).
# It also adds:
#   - the layout JSON kept whole: sd-dynamic-prompts takes its braces out and the prompt comments, always on in reForge,
#     cut its "#" colors (native/layout.py), which Forge Neo repairs in its patches and reForge has no place for;
#   - the "Ming" schedule type, upstream's grid with the shift of the picture's size (native/protocol.py): reForge's own
#     schedule types run at one fixed shift, 3.16;
#   - transparent backgrounds: reForge saves the alpha the autoencoder decodes in every picture, so one nobody asked to
#     be transparent goes on white and a requested one keeps its alpha, cleaned (native/alpha.py);
#   - an edit's starting noise shuffled, so that the seed that made a picture can edit it (native/edit_noise.py).
# Design-Layer decomposition (extra frames) is Forge Neo only.
# All in memory, before any model loads; no reForge file is edited.

import functools
import re
import sys
import types

import torch
import torch.nn.functional as F

from .native import alpha, edit_noise, protocol
from .native.layout import restore_layout_json

TAG = "[Ming-Image]"
SCRIPT_TITLE = "Ming-Image"  # the title of the extension's script, as reForge lists it
FAMILY = "MingImage"
RECIPE = "ming_edit"
RECIPE_MODULE = "ming_extension"  # a module of the extension's own under modules_forge.comfy_recipes
FUNCTION = "text_encode_ming_edit"
SCHEDULER_NAME = "ming"
SCHEDULER_LABEL = "Ming"
DEFAULTS = {"steps": 12, "cfg": 1.0, "sampler": "euler", "scheduler": SCHEDULER_NAME}  # upstream's, as the ming preset

# the running generation, and the key of an edit's reference pictures while it samples
_generation = {"p": None, "edit_key": 0}


def available() -> bool:
    try:
        import comfy.text_encoders.ming_image  # noqa: F401
        import modules_forge.comfy_recipes  # noqa: F401
        import modules_forge.family_hints  # noqa: F401
    except Exception:
        return False
    return True


def check() -> list[str]:
    problems = []
    try:
        import inspect

        from modules_forge import family_hints

        if not isinstance(getattr(family_hints, "RECIPES", None), dict) or not isinstance(getattr(family_hints, "HINTS", None), dict):
            problems.append("modules_forge.family_hints has no RECIPES / HINTS dictionaries")
        elif FAMILY not in family_hints.HINTS:
            problems.append(f"reForge has no {FAMILY} family")
        import comfy.text_encoders.ming_image as te

        if "images" not in inspect.signature(te.MingImageTokenizer.tokenize_with_weights).parameters:
            problems.append("ComfyUI's Ming-Image tokenizer takes no pictures")
        import comfy.samplers

        if not isinstance(getattr(comfy.samplers, "SCHEDULER_HANDLERS", None), dict) or not hasattr(comfy.samplers, "SchedulerHandler"):
            problems.append("comfy.samplers has no SCHEDULER_HANDLERS / SchedulerHandler")
        from modules import sd_schedulers

        if not hasattr(sd_schedulers, "Scheduler") or not isinstance(getattr(sd_schedulers, "schedulers_map", None), dict):
            problems.append("modules.sd_schedulers has no Scheduler / schedulers_map")
    except Exception as e:
        problems.append(f"{type(e).__name__}: {e}")
    return problems


def report(problems: list[str]) -> None:
    print(f"{TAG} reForge is missing what the extension needs, so it stays disabled (reForge is unchanged):")
    for problem in problems:
        print(f"    - {problem}")


def set_generation(p) -> None:
    _generation.update(p=p, edit_key=0)


def before_sampling(p) -> None:
    pictures = [x for x in getattr(p, "_reference_pixels", None) or () if isinstance(x, torch.Tensor)]
    _generation["edit_key"] = edit_noise.pictures_key(pictures)


def hook_noise() -> None:
    """Every noise reForge samples from comes from comfy.sample.prepare_noise; it is only changed during an edit."""
    import comfy.sample

    if getattr(comfy.sample, "_ming_noise", False):
        return  # a UI reload imports the script again, and another extension may have wrapped the function since
    original = comfy.sample.prepare_noise

    @functools.wraps(original)
    def prepare_noise(*args, **kwargs):
        return edit_noise.shuffle(original(*args, **kwargs), _generation["edit_key"])

    comfy.sample.prepare_noise, comfy.sample._ming_noise = prepare_noise, True


def pass_size() -> tuple:
    """(width, height) of the pass being conditioned (the hires one in the hires pass), or (None, None)."""
    p = _generation["p"]
    if p is None:
        return None, None
    if getattr(p, "is_hr_pass", False) and getattr(p, "hr_upscale_to_x", 0):
        return int(p.hr_upscale_to_x), int(p.hr_upscale_to_y)
    return int(getattr(p, "width", 0) or 0) or None, int(getattr(p, "height", 0) or 0) or None


def to_target(image: torch.Tensor, width, height) -> torch.Tensor:
    """(1, H, W, C) in [0, 1] -> the result's size, bilinear with antialias as upstream's processor (its own size
    outside a generation)."""
    if not width or not height or tuple(image.shape[1:3]) == (height, width):
        return image
    pixels = F.interpolate(image.movedim(-1, 1).float(), size=(height, width), mode="bilinear", align_corners=False, antialias=True)
    return pixels.clamp(0, 1).movedim(1, -1)


def text_encode_ming_edit(clip, prompt, vae=None, image1=None, image2=None, image3=None, image4=None, image5=None,
                          image6=None, image7=None, image8=None, image9=None, image10=None):
    """The ming_edit recipe: the prompt with the reference pictures, and their reference frames for the DiT."""
    import node_helpers

    pictures = [x[..., :3] for x in (image1, image2, image3, image4, image5, image6, image7, image8, image9, image10) if x is not None]
    prompt = restore_layout_json(prompt)
    conditioning = clip.encode_from_tokens_scheduled(clip.tokenize(prompt, images=pictures))
    if pictures and vae is not None:
        width, height = pass_size()
        with torch.inference_mode():
            latents = [vae.encode(to_target(x, width, height)) for x in pictures]
        conditioning = node_helpers.conditioning_set_values(conditioning, {"reference_latents": latents}, append=True)
    return conditioning


# --- the Ming schedule type ------------------------------------------------------------------------------------------

def family_shift() -> float:
    """The shift reForge gives Ming-Image when nobody sets one."""
    import comfy.supported_models

    return float(comfy.supported_models.MingImage.sampling_settings.get("shift", 0.0))


def sampling_shift(model_sampling) -> float:
    """The shift of the pass: one set by the user (reForge patches the model with it), else upstream's for the size."""
    current = getattr(model_sampling, "shift", None)
    if current is not None and abs(float(current) - family_shift()) > 1e-6:
        return float(current)
    width, height = pass_size()
    if not width or not height:
        width = height = 1024
    return protocol.dynamic_shift(height // 8, width // 8)


def _ming_sigmas(model_sampling, steps):
    """ComfyUI's scheduler call (model_sampling, steps)."""
    return protocol.schedule(int(steps), sampling_shift(model_sampling))


def _ming_sigmas_a1111(n, sigma_min=None, sigma_max=None, inner_model=None, device="cpu", **kwargs):
    return protocol.schedule(int(n), sampling_shift(None)).to(device)


def register_scheduler() -> None:
    """Ming in the Schedule type list (reForge's own list) and in ComfyUI's table, which reForge's native sampling reads."""
    import comfy.samplers
    from modules import sd_schedulers, shared

    comfy.samplers.SCHEDULER_HANDLERS[SCHEDULER_NAME] = comfy.samplers.SchedulerHandler(_ming_sigmas)
    if SCHEDULER_NAME not in comfy.samplers.SCHEDULER_NAMES:
        comfy.samplers.SCHEDULER_NAMES.append(SCHEDULER_NAME)
    if SCHEDULER_LABEL in sd_schedulers.schedulers_map:
        return  # a UI reload imports the script again
    entry = sd_schedulers.Scheduler(SCHEDULER_NAME, SCHEDULER_LABEL, _ming_sigmas_a1111)
    every = getattr(sd_schedulers, "all_schedulers", None)
    if isinstance(every, list) and entry not in every:
        every.append(entry)
    hidden = getattr(getattr(shared, "opts", None), "hide_schedulers", None) or []
    if entry.label not in hidden and entry not in sd_schedulers.schedulers:
        sd_schedulers.schedulers.append(entry)
    sd_schedulers.schedulers_map.update({entry.name: entry, entry.label: entry})


# --- transparent backgrounds -----------------------------------------------------------------------------------------

def finish_picture(image, transparent: bool):
    """The picture to save, from the RGBA one reForge decodes: on white, or with its alpha cleaned when transparency was
    asked for (RGB when that alpha turns out opaque)."""
    if image.mode != "RGBA":
        return image
    from PIL import Image

    if transparent:
        import numpy as np

        return alpha.attach(image.convert("RGB"), np.asarray(image.getchannel("A"), dtype=np.float32) / 255.0)
    return Image.alpha_composite(Image.new("RGBA", image.size, (255, 255, 255, 255)), image).convert("RGB")


def mark_verified() -> None:
    """Puts the extension's script in reForge's list of verified third-party scripts, for every family: it acts on
    Ming-Image only and does nothing on the others, so reForge's "not verified with third-party scripts" notice, written
    on every generation of a family reForge has not verified, need not name it."""
    try:
        from modules_forge import feature_gate
    except Exception:
        return
    entries = tuple(getattr(feature_gate, "VERIFIED_THIRD_PARTY", None) or ())
    pattern = SCRIPT_TITLE.lower()
    if all(entry[0] != pattern for entry in entries):
        feature_gate.VERIFIED_THIRD_PARTY = entries + ((pattern, "*"),)


def apply() -> None:
    mark_verified()
    register_scheduler()
    hook_noise()
    from modules_forge import comfy_recipes, family_hints

    name = f"{comfy_recipes.__name__}.{RECIPE_MODULE}"
    module = sys.modules.get(name)
    if module is None:
        module = types.ModuleType(name, "Ming-Image editing recipe of the ming-image-forge-neo extension")
        sys.modules[name] = module
        setattr(comfy_recipes, RECIPE_MODULE, module)
    setattr(module, FUNCTION, text_encode_ming_edit)
    family_hints.RECIPES.setdefault(RECIPE, {"function": f"{RECIPE_MODULE}.{FUNCTION}", "applies_to": "encode"})
    hints = family_hints.HINTS[FAMILY]
    recipes = tuple(hints.get("recipes") or ())
    if RECIPE in recipes:
        return  # a UI reload imports the script again
    hints["recipes"] = recipes + (RECIPE,)
    defaults = hints.setdefault("defaults", {})
    defaults.setdefault("recipes", {}).setdefault(RECIPE, {})
    for key, value in DEFAULTS.items():
        defaults.setdefault(key, value)
    print(f"{TAG} reForge: editing with reference pictures (the Reference images field), the Ming schedule type, "
          "transparent backgrounds, and layout prompts kept whole with sd-dynamic-prompts and # colors")


def is_ming(p) -> bool:
    return getattr(getattr(getattr(p, "sd_model", None), "family", None), "name", None) == FAMILY


_EXTRA_NETWORK = re.compile(r"<\w+:[^>]+>")


def repair(sources, processed):
    """The prompt the model gets: the layout as written when only its "#" comments (and braces) were taken out of it,
    else processed with its braces put back; upstream's transparency phrase stays in front, and anything that is no
    layout stays as it came. sources: the prompts it may have been written as. reForge has already taken the <lora:...>
    tags out of processed by then."""
    if not isinstance(processed, str):
        return processed
    whole = processed
    for written in sources:
        if whole == processed and isinstance(written, str):
            whole = alpha.recover_layout(_EXTRA_NETWORK.sub("", written), processed)
    phrase, body = alpha.split(whole)
    restored = restore_layout_json(body)
    return whole if restored == body else alpha.join(phrase, restored)


def repair_prompts(p) -> None:
    """Every prompt of this batch, first pass and hires fix, made whole again in place (the lists reForge encodes)."""
    first = int(getattr(p, "iteration", 0) or 0) * int(getattr(p, "batch_size", 1) or 1)
    # reForge cuts the comments out of hr_prompt itself, and keeps what it cut them from in unstripped_all_hr_prompts
    for attribute, written, uncut in (("prompts", ("prompt",), "unstripped_all_prompts"),
                                      ("hr_prompts", ("hr_prompt", "prompt"), "unstripped_all_hr_prompts")):
        prompts = getattr(p, attribute, None)
        if not isinstance(prompts, list) or not prompts:
            continue
        kept = (getattr(p, uncut, None) or [])[first:]
        for i, text in enumerate(prompts):
            sources = []
            for name in written:
                value = getattr(p, name, None)
                sources.append(value[min(first + i, len(value) - 1)] if isinstance(value, list) and value else value)
            prompts[i] = repair(sources + kept[i:i + 1], text)
