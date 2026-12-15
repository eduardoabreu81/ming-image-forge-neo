# Ming-Image support for Forge Neo
# The engine's set_shift on both Forge Neo calling conventions: a newer Forge Neo's set_shift(shift, width, height),
# which returns the shift applied for the infotext and reads the UI preset's architecture and Shift checkbox from the
# preset registry, and an older one's set_shift(shift, *args, **kwargs), which returns nothing and keeps the preset's
# options in Settings ({arch}_show_shift). Since 2026-12-13 set_shift(shift) takes no size: pass_size.py hands it over.
# CPU only, with stand-ins for the Forge modules engine.py imports.

import importlib
import math
import sys
import types
import unittest
from contextlib import contextmanager


def module(name, **attributes):
    result = types.ModuleType(name)
    for key, value in attributes.items():
        setattr(result, key, value)
    return result


class NewBase:
    """A newer Forge Neo's ForgeDiffusionEngine.set_shift: the size is required, the shift applied is returned."""

    def set_shift(self, shift, width, height):
        if not self.use_shift:
            return None
        self.applied = shift
        return shift


class CurrentBase:
    """Forge Neo's ForgeDiffusionEngine.set_shift since 2026-12-13 (8ab99171): the shift alone."""

    def set_shift(self, shift):
        if not self.use_shift:
            return None
        self.applied = shift
        return shift


class OldBase:
    """An older Forge Neo's ForgeDiffusionEngine.set_shift: anything after the shift is ignored, nothing returned."""

    def set_shift(self, shift, *args, **kwargs):
        if not self.use_shift:
            return
        self.applied = shift


class Preset:
    def __init__(self, arch, shift):
        self.arch, self.shift = arch, shift


@contextmanager
def installed(stubs):
    """The stubs in sys.modules for the duration, and the extension's modules re-imported against them."""
    saved = {name: sys.modules.get(name) for name in stubs}
    ours = {name: mod for name, mod in sys.modules.items() if name.startswith("forge_ming")}
    sys.modules.update(stubs)
    for name in ours:
        del sys.modules[name]
    try:
        yield
    finally:
        for name, mod in saved.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod
        for name in [n for n in sys.modules if n.startswith("forge_ming")]:
            del sys.modules[name]
        sys.modules.update(ours)


def forge(base, opts, all_presets=None):
    """Stand-ins for Forge Neo: with all_presets, a Forge Neo with the preset registry (register_arch, ALL_PRESETS)."""
    presets = module("modules_forge.presets")
    stubs = {"modules_forge": module("modules_forge"), "modules_forge.presets": presets}
    if all_presets is not None:
        presets.register_arch = lambda arch, preset: None
        stubs["modules_forge.main_entry"] = module("modules_forge.main_entry", ALL_PRESETS=all_presets)
    stubs.update({
        "modules": module("modules"), "modules.shared": module("modules.shared", opts=types.SimpleNamespace(**opts)),
        "backend": module("backend"),
        "backend.memory_management": module("backend.memory_management", should_use_bf16=lambda device: False),
        "backend.args": module("backend.args", dynamic_args=types.SimpleNamespace()),
        "backend.diffusion_engine": module("backend.diffusion_engine"),
        "backend.diffusion_engine.base": module("backend.diffusion_engine.base", ForgeDiffusionEngine=base,
                                                ForgeObjects=object),
        "backend.patcher": module("backend.patcher"),
        "backend.patcher.clip": module("backend.patcher.clip", CLIP=object),
        "backend.patcher.unet": module("backend.patcher.unet", UnetPatcher=object),
        "backend.patcher.vae": module("backend.patcher.vae", VAE=object),
        "huggingface_guess": module("huggingface_guess"),
        "huggingface_guess.latent": module("huggingface_guess.latent", LatentFormat=object),
        "huggingface_guess.model_list": module("huggingface_guess.model_list", BASE=object,
                                               ModelType=types.SimpleNamespace(FLOW="FLOW")),
    })
    return stubs


def engine():
    engine_module = importlib.import_module("forge_ming.native.engine")
    result = engine_module.MingImageEngine.__new__(engine_module.MingImageEngine)
    result.use_shift = True
    return result


def upstream(width, height):
    from forge_ming.native import protocol

    return protocol.dynamic_shift(height // 8, width // 8)


class TestNewForge(unittest.TestCase):
    PRESETS = {"Ming-Image": Preset("ming", False), "Ming-Image Layer": Preset("ming-layer", False),
               "Ming-Image Slider": Preset("ming", True), "Flux": Preset("flux", True)}

    def run_on(self, preset, shift, width, height):
        with installed(forge(NewBase, {"forge_preset": preset}, self.PRESETS)):
            model = engine()
            # positionally, as the new base class takes it
            returned = model.set_shift(shift, width, height)
            return returned, model.applied, upstream(width, height)

    def test_hidden_slider_returns_upstreams_shift_for_the_size(self):
        returned, applied, expected = self.run_on("Ming-Image", 3.86, 768, 768)
        self.assertAlmostEqual(returned, expected)
        self.assertEqual(returned, applied)
        self.assertLess(returned, 3.86)
        # by keyword, as processing.py calls it; 1024 x 1024 and up: e^1.35
        with installed(forge(NewBase, {"forge_preset": "Ming-Image Layer"}, self.PRESETS)):
            model = engine()
            returned = model.set_shift(shift=3.86, width=1024, height=1024)
            self.assertAlmostEqual(returned, math.exp(1.35))
            self.assertEqual(returned, model.applied)

    def test_shown_slider_of_any_ming_preset_returns_the_slider(self):
        returned, applied, _ = self.run_on("Ming-Image Slider", 5.0, 768, 768)
        self.assertEqual((returned, applied), (5.0, 5.0))

    def test_other_architecture_or_unknown_preset_takes_upstreams_shift(self):
        for preset in ("Flux", "gone"):
            returned, applied, expected = self.run_on(preset, 5.0, 512, 512)
            self.assertAlmostEqual(returned, expected)
            self.assertEqual(returned, applied)

    def test_without_size_falls_back_to_upstreams_1024_shift(self):
        with installed(forge(NewBase, {"forge_preset": "Ming-Image"}, self.PRESETS)):
            model = engine()
            from forge_ming.native.model import SHIFT

            self.assertEqual(model.set_shift(3.86), SHIFT)
            self.assertEqual(model.applied, SHIFT)

    def test_no_shift_without_use_shift(self):
        with installed(forge(NewBase, {"forge_preset": "Ming-Image"}, self.PRESETS)):
            model = engine()
            model.use_shift = False
            self.assertIsNone(model.set_shift(3.86, 1024, 1024))

    def test_preset_helpers(self):
        with installed(forge(NewBase, {"forge_preset": "Ming-Image Slider"}, self.PRESETS)):
            from forge_ming.native import presets

            self.assertEqual(presets.preset_arch(), "ming")
            self.assertEqual(presets.preset_arch("Ming-Image Layer"), "ming-layer")
            self.assertEqual(presets.preset_arch("gone"), "")
            self.assertTrue(presets.shift_shown())
            self.assertFalse(presets.shift_shown("Ming-Image"))
            self.assertFalse(presets.shift_shown("gone"))


def processing():
    """Forge's modules.processing since 2026-12-13, as far as set_shift goes."""

    class Processing:
        def __init__(self, sd_model, **values):
            self.sd_model, self.shifts = sd_model, []
            self.__dict__.update(values)

        def shifted(self):
            self.shifts.append(self.sd_model.set_shift(shift=self.distilled_cfg_scale))

    class Txt2Img(Processing):
        enable_hr = False

        def sample(self):
            self.shifted()
            return self.sample_hr_pass() if self.enable_hr else "first"

        def sample_hr_pass(self):
            self.shifted()
            return "hires"

    class Img2Img(Processing):
        def sample(self):
            self.shifted()
            return "img2img"

    return types.SimpleNamespace(StableDiffusionProcessingTxt2Img=Txt2Img, StableDiffusionProcessingImg2Img=Img2Img)


class TestCurrentForge(unittest.TestCase):
    PRESETS = TestNewForge.PRESETS

    @contextmanager
    def forge(self, preset):
        with installed(forge(CurrentBase, {"forge_preset": preset}, self.PRESETS)):
            from forge_ming.native import pass_size

            result = processing()
            pass_size.hook(result)
            model = engine()
            model.is_ming_image = True
            yield result, model

    def test_every_pass_gets_the_shift_of_its_own_size(self):
        with self.forge("Ming-Image") as (forge_, model):
            job = forge_.StableDiffusionProcessingTxt2Img(model, width=768, height=512, enable_hr=True, hr_upscale_to_x=1536,
                                                          hr_upscale_to_y=1024, distilled_cfg_scale=3.86)
            nested = forge_.StableDiffusionProcessingImg2Img(model, width=640, height=640, distilled_cfg_scale=3.86)
            self.assertEqual((job.sample(), nested.sample(), job.sample()), ("hires", "img2img", "hires"))
            self.assertEqual(job.shifts, [upstream(768, 512), upstream(1536, 1024)] * 2)
            self.assertEqual(nested.shifts, [upstream(640, 640)])

    def test_the_slider_when_it_is_shown(self):
        with self.forge("Ming-Image Slider") as (forge_, model):
            job = forge_.StableDiffusionProcessingTxt2Img(model, width=768, height=512, distilled_cfg_scale=5.0)
            job.sample()
            self.assertEqual(job.shifts, [5.0])

    def test_other_models_are_left_alone(self):
        with self.forge("Flux") as (forge_, _):
            other = types.SimpleNamespace(set_shift=lambda shift: shift)
            job = forge_.StableDiffusionProcessingImg2Img(other, width=768, height=512, distilled_cfg_scale=5.0)
            job.sample()
            self.assertEqual(job.shifts, [5.0])
            self.assertFalse(hasattr(other, "ming_pass_size"))


class TestOldForge(unittest.TestCase):
    def run_on(self, opts, **kwargs):
        with installed(forge(OldBase, opts)):
            model = engine()
            # by keyword, as an older Forge Neo's processing.py calls it
            returned = model.set_shift(**kwargs)
            return returned, model.applied

    def test_hidden_slider_applies_upstreams_shift(self):
        returned, applied = self.run_on({"forge_preset": "ming", "ming_show_shift": False},
                                        shift=3.86, width=768, height=768)
        self.assertAlmostEqual(applied, upstream(768, 768))
        self.assertEqual(returned, applied)

    def test_shown_slider_applies_its_value(self):
        returned, applied = self.run_on({"forge_preset": "ming-layer", "ming-layer_show_shift": True},
                                        shift=4.5, width=768, height=768)
        self.assertEqual((returned, applied), (4.5, 4.5))

    def test_other_preset_applies_upstreams_shift(self):
        _, applied = self.run_on({"forge_preset": "flux", "flux_show_shift": True}, shift=4.5, width=1024,
                                 height=1024)
        self.assertAlmostEqual(applied, math.exp(1.35))

    def test_preset_helpers(self):
        with installed(forge(OldBase, {"forge_preset": "ming", "ming_show_shift": True})):
            from forge_ming.native import presets

            self.assertEqual(presets.preset_arch(), "ming")
            self.assertEqual(presets.preset_arch("ming-layer"), "ming-layer")
            self.assertTrue(presets.shift_shown())
            self.assertFalse(presets.shift_shown("ming-layer"))


if __name__ == "__main__":
    unittest.main()
