# Ming-Image support for Forge Neo
# The "ming" and "ming-layer" UI presets, added at runtime, in whichever preset system the installed Forge Neo has:
#   - the preset registry (Forge Neo's presets rewrite): presets are JSON files, and an extension adds an architecture
#     with register_arch from on_ui_settings, since Forge clears them before every UI build. A preset Forge already has
#     is left as it is; the presets then show in the Presets Editor, where the user can change them;
#   - before it: PresetArch gains a member and the preset's options are registered through Forge Neo's own
#     presets.register, so they match every other preset (same mechanism as the MOSS-Image extension).
# A negative Shift hides the slider by default: the engine then takes upstream's shift for the image size, and the
# slider's value when it is shown.

from enum import Enum

from modules_forge import presets

PRESET = "ming"
LAYER_PRESET = "ming-layer"
# the presets' names in the registry: the UI Preset dropdown shows them
NAME = "Ming-Image"
LAYER_NAME = "Ming-Image Layer"

# upstream's text-to-image sampling (inference_profile.py): flow Euler, 12 steps, no CFG; shift e^1.35 at 1024+
SAMPLER = "Euler"
SCHEDULER = "Ming"
FALLBACK_SCHEDULER = "Simple"
STEPS = 12
CFG = 1.0
SHIFT = -3.86
# Design-Layer (inference_profile.py's layer_decompose): 12 steps, CFG 2.0 in upstream's form pos + s (pos - neg), that
# is Forge's 3.0; dynamic shift as for Design
LAYER_STEPS = 12
LAYER_CFG = 3.0


def _add_enum_member(enum_cls: type[Enum], name: str) -> Enum:
    if name in enum_cls.__members__:
        return enum_cls[name]

    value = max(m.value for m in enum_cls) + 1
    member = object.__new__(enum_cls)
    member._name_ = name
    member._value_ = value
    member.__objclass__ = enum_cls
    member._sort_order_ = len(enum_cls._member_names_)

    # EnumType.__setattr__ refuses new members, so go through type
    type.__setattr__(enum_cls, name, member)
    enum_cls._member_map_[name] = member
    enum_cls._member_names_.append(name)
    enum_cls._value2member_map_[value] = member
    if hasattr(enum_cls, "_hashable_values_"):
        enum_cls._hashable_values_.append(value)
    return member


def _is_preset_option(key: str) -> bool:
    return any(key.startswith(f"{name}_") or key.endswith(f"_{name}") for name in (PRESET, LAYER_PRESET))


def uses_registry() -> bool:
    """Whether this Forge Neo has the preset registry (register_arch) rather than the per-architecture tables."""
    return hasattr(presets, "register_arch")


def _name(name: str | None) -> str:
    if name is not None:
        return name
    from modules import shared

    return getattr(shared.opts, "forge_preset", "") or ""


def _registry_preset(name: str):
    # main_entry rebinds ALL_PRESETS at every UI build (make_checkpoint_manager_ui): read it from the module each time
    from modules_forge import main_entry

    return getattr(main_entry, "ALL_PRESETS", {}).get(name)


def preset_arch(name: str | None = None) -> str:
    """The architecture of the UI preset `name`, the one on screen by default. With the registry the name is free
    text ("Ming-Image", or a user's own "Ming-Image Fast") and the architecture is a field of the preset; before it the
    name is the architecture. "" for a name the registry does not know."""
    name = _name(name)
    if not uses_registry():
        return name
    return str(getattr(_registry_preset(name), "arch", "") or "")


def shift_shown(name: str | None = None) -> bool:
    """Whether the UI preset `name`, the one on screen by default, shows the Shift slider: with the registry, the
    preset's "shift" (a checkbox of the Presets Editor); before it, the {arch}_show_shift option of its Settings page."""
    name = _name(name)
    if not uses_registry():
        from modules import shared

        return bool(getattr(shared.opts, f"{name}_show_shift", False))
    return bool(getattr(_registry_preset(name), "shift", False))


def _scheduler() -> str:
    from modules import sd_schedulers

    # without the Ming scheduler (it failed to register), Simple: the same shifted curve, on Forge's grid
    return SCHEDULER if SCHEDULER in sd_schedulers.schedulers_map else FALLBACK_SCHEDULER


def preset(arch: str = PRESET) -> dict:
    """The preset for register_arch, "ming" or "ming-layer": the same values in txt2img, Hires. fix and img2img; a size
    of 0 keeps the one on screen, as in Forge's own presets. Both hide the Shift slider, as SHIFT is negative."""
    name, steps, cfg = (LAYER_NAME, LAYER_STEPS, LAYER_CFG) if arch == LAYER_PRESET else (NAME, STEPS, CFG)
    first = {"sampler": SAMPLER, "scheduler": _scheduler(), "step": steps, "cfg": cfg, "width": 0, "height": 0,
             "batch_size": 1, "shift": abs(SHIFT)}
    hires = {"sampler": "Use same sampler", "scheduler": "Use same scheduler", "step": steps, "cfg": cfg,
             "width": 0, "height": 0, "shift": abs(SHIFT)}
    return {"name": name, "arch": arch, "t2i": first, "hr": hires, "i2i": dict(first), "shift": SHIFT > 0}


def _register_arch() -> None:
    for arch in (PRESET, LAYER_PRESET):
        try:
            if arch not in presets.PresetArch.choices():  # already there: Forge's own, or registered this UI build
                presets.register_arch(arch, preset(arch))
        except Exception as e:
            # the model still works: Euler, Ming, 12 steps, CFG 1 (3 for Design-Layer) by hand
            print(f"[Ming-Image] could not add the {arch} UI preset: {e}")


def hook() -> None:
    """With the preset registry, register both presets at every UI build. scripts/ming_image.py calls this on every
    load of the extension's scripts, a UI reload included, since Forge clears the callbacks then."""
    if not uses_registry():
        return
    from modules import script_callbacks

    script_callbacks.on_ui_settings(_register_arch)


def register() -> None:
    """The per-architecture tables of a Forge Neo without the preset registry (with it, hook() does the work)."""
    if uses_registry():
        return
    scheduler = _scheduler()
    for name, steps, cfg in ((PRESET, STEPS, CFG), (LAYER_PRESET, LAYER_STEPS, LAYER_CFG)):
        arch = _add_enum_member(presets.PresetArch, name)
        presets.SAMPLERS[arch] = SAMPLER
        presets.SCHEDULERS[arch] = scheduler
        presets.STEPS[arch] = steps
        presets.CFG[arch] = cfg
        if hasattr(presets, "SHIFT"):
            presets.SHIFT[arch] = SHIFT

    from modules import shared

    templates: dict = {}
    presets.register(templates)
    for key, info in templates.items():
        if _is_preset_option(key) and key not in shared.opts.data_labels:
            shared.opts.add_option(key, info)
