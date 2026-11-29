# Ming-Image support for Forge Neo
# The "ming" and "ming-layer" UI presets, added at runtime: PresetArch gains a member and the preset's options are registered through
# Forge Neo's own presets.register, so they match every other preset (same mechanism as the MOSS-Image extension).
# A negative Shift hides the slider by default: the engine then takes upstream's shift for the image size, and the
# slider's value when it is shown.

from enum import Enum

from modules_forge import presets

PRESET = "ming"
LAYER_PRESET = "ming-layer"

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


def register() -> None:
    from modules import sd_schedulers

    # without the Ming scheduler (it failed to register), Simple: the same shifted curve, on Forge's grid
    scheduler = SCHEDULER if SCHEDULER in sd_schedulers.schedulers_map else FALLBACK_SCHEDULER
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
