# Ming-Image support for Forge Neo
# The extension's options, on a page of their own: Settings > Stable Diffusion > Ming-Image (as the SenseNova and
# MOSS-Image extensions do). Reading an option outside Forge Neo (CPU tests), or before it exists, gives its default.
# Changing one changes the conditioning, so Forge's prompt cache is cleared.

SECTION = ("ming_image", "Ming-Image")
CATEGORY = "sd"

REFERENCE_INPUT = "ming_img2img_reference"
REFERENCE_INPUT_LABEL = "[Ming-Image] Use the img2img picture as a reference image (editing)"
REFERENCE_INPUT_INFO = ("the img2img picture goes in the prompt and in the DiT as the edit's reference, before "
                        "ImageStitch's images; use Denoising strength 1 for a plain edit; off = ordinary img2img. "
                        "Ming-Image Design-Layer always decomposes the img2img picture")

DEFAULTS = {REFERENCE_INPUT: True}


def get(name: str):
    try:
        from modules.shared import opts

        return getattr(opts, name, DEFAULTS[name])
    except Exception:
        return DEFAULTS[name]


def reference_input() -> bool:
    return bool(get(REFERENCE_INPUT))


def clear_prompt_cache() -> None:
    from modules.processing import StableDiffusionProcessing

    StableDiffusionProcessing.cached_c = [None, None, None]
    StableDiffusionProcessing.cached_uc = [None, None, None]


def register() -> None:
    from modules import shared
    from modules.options import OptionInfo

    options = {
        REFERENCE_INPUT: OptionInfo(DEFAULTS[REFERENCE_INPUT], REFERENCE_INPUT_LABEL).info(REFERENCE_INPUT_INFO),
    }
    for name, info in options.items():
        if name in shared.opts.data_labels:
            continue
        info.onchange = clear_prompt_cache
        info.section = SECTION
        info.category_id = CATEGORY
        shared.opts.add_option(name, info)
