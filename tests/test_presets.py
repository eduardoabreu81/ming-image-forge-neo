# Ming-Image support for Forge Neo
# The ming and ming-layer UI presets in both preset systems of Forge Neo: the registry (register_arch, from
# on_ui_settings) and the older per-architecture tables (PresetArch member + presets.register). CPU only, with
# stand-ins for the few Forge modules presets.py touches.

import enum
import importlib
import sys
import types
import unittest
from contextlib import contextmanager

SAMPLING = {"sampler", "scheduler", "step", "cfg", "width", "height", "batch_size", "dcfg", "shift"}


def module(name, **attributes):
    result = types.ModuleType(name)
    for key, value in attributes.items():
        setattr(result, key, value)
    return result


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


def schedulers(*names):
    return module("modules.sd_schedulers", schedulers_map={n: object() for n in names})


def registry(builtin=("sd", "flux")):
    registered = {}

    class PresetArch:
        @staticmethod
        def choices():
            return list(builtin) + list(registered)

    def register_arch(arch, preset):
        assert arch not in PresetArch.choices()
        registered[arch] = preset

    return module("modules_forge.presets", PresetArch=PresetArch, register_arch=register_arch), registered


def callbacks():
    added = []
    return module("modules.script_callbacks", on_ui_settings=added.append), added


class TestRegistry(unittest.TestCase):
    def stubs(self, presets_module, *scheduler_names):
        script_callbacks, added = callbacks()
        stubs = {"modules": module("modules"), "modules_forge": module("modules_forge"),
                 "modules_forge.presets": presets_module, "modules.sd_schedulers": schedulers(*scheduler_names),
                 "modules.script_callbacks": script_callbacks}
        return stubs, added

    def test_registers_both_at_ui_settings(self):
        presets_module, registered = registry()
        stubs, added = self.stubs(presets_module, "Ming")
        with installed(stubs):
            presets = importlib.import_module("forge_ming.native.presets")
            self.assertTrue(presets.uses_registry())
            presets.register()  # the tables' path does nothing here
            self.assertEqual(registered, {})
            presets.hook()
            self.assertEqual(len(added), 1)  # one callback for both presets
            added[0]()
            added[0]()  # a second UI build in the same run: already there, no error
        self.assertEqual(sorted(registered), ["ming", "ming-layer"])
        for arch, name, cfg in (("ming", "Ming-Image", 1.0), ("ming-layer", "Ming-Image Layer", 3.0)):
            preset = registered[arch]
            self.assertEqual((preset["name"], preset["arch"]), (name, arch))
            self.assertEqual((preset["t2i"]["sampler"], preset["t2i"]["scheduler"], preset["t2i"]["step"],
                              preset["t2i"]["cfg"]), ("Euler", "Ming", 12, cfg))
            self.assertEqual(preset["hr"]["sampler"], "Use same sampler")
            # SHIFT -3.86 of the tables: the slider hidden, 3.86 underneath
            self.assertIs(preset["shift"], False)
            for part in ("t2i", "hr", "i2i"):
                self.assertLessEqual(set(preset[part]), SAMPLING)
                self.assertEqual((preset[part]["width"], preset[part]["height"]), (0, 0))
                self.assertEqual(preset[part]["shift"], 3.86)

    def test_falls_back_to_simple(self):
        presets_module, registered = registry()
        stubs, added = self.stubs(presets_module)
        with installed(stubs):
            presets = importlib.import_module("forge_ming.native.presets")
            presets.hook()
            added[0]()
        self.assertEqual({registered[a]["t2i"]["scheduler"] for a in ("ming", "ming-layer")}, {"Simple"})

    def test_leaves_a_built_in_preset_alone(self):
        presets_module, registered = registry(builtin=("sd", "ming"))
        stubs, added = self.stubs(presets_module, "Ming")
        with installed(stubs):
            presets = importlib.import_module("forge_ming.native.presets")
            presets.hook()
            added[0]()
        self.assertEqual(sorted(registered), ["ming-layer"])


class TestTables(unittest.TestCase):
    def test_adds_members_and_options(self):
        PresetArch = enum.Enum("PresetArch", {"sd": 1, "flux": 2})
        tables = {name: {} for name in ("SAMPLERS", "SCHEDULERS", "STEPS", "CFG", "SHIFT")}

        def register(templates):
            for arch in PresetArch:
                templates[f"{arch.name}_t2i_step"] = types.SimpleNamespace(default=tables["STEPS"].get(arch, 20))
                templates[f"forge_checkpoint_{arch.name}"] = types.SimpleNamespace(default=None)

        added = {}
        opts = types.SimpleNamespace(data_labels={}, add_option=added.__setitem__)
        stubs = {"modules": module("modules"), "modules_forge": module("modules_forge"),
                 "modules_forge.presets": module("modules_forge.presets", PresetArch=PresetArch, register=register,
                                                 **tables),
                 "modules.sd_schedulers": schedulers("Ming"), "modules.shared": module("modules.shared", opts=opts)}
        with installed(stubs):
            presets = importlib.import_module("forge_ming.native.presets")
            self.assertFalse(presets.uses_registry())
            presets.hook()  # nothing to hook without the registry
            presets.register()
        self.assertIn("ming", PresetArch.__members__)
        self.assertIn("ming-layer", PresetArch.__members__)
        self.assertEqual(tables["SCHEDULERS"][PresetArch["ming"]], "Ming")
        self.assertEqual(tables["CFG"][PresetArch["ming-layer"]], 3.0)
        self.assertEqual(tables["SHIFT"][PresetArch["ming"]], -3.86)
        self.assertEqual(sorted(added), ["forge_checkpoint_ming", "forge_checkpoint_ming-layer", "ming-layer_t2i_step",
                                         "ming_t2i_step"])
        self.assertEqual(added["ming_t2i_step"].default, 12)


if __name__ == "__main__":
    unittest.main()
