"""reForge CPU check of Ming-Image's editing recipe and layout repair (no weights, no GPU).
Not part of the unittest suite (it needs a reForge install). From the reForge folder, with its venv:
    venv\\Scripts\\python.exe <extension>\\tests\\reforge_cpu_check.py <extension folder>"""
import json
import math
import os
import re
import sys
import types

REFORGE = os.getcwd()
EXT = sys.argv[1]
sys.argv = sys.argv[:1]  # the WebUI's own argument parser reads the command line when its modules load
sys.path[:0] = [REFORGE, EXT]

import comfy.cli_args  # noqa: E402
import torch  # noqa: E402

comfy.cli_args.args.cpu = True
import comfy.supported_models  # noqa: E402
from modules import initialize  # noqa: E402

initialize.imports()
from modules import shared_init  # noqa: E402

shared_init.initialize()
from modules_forge import families, family_controls, family_hints, family_ui, native_pipeline  # noqa: E402

from forge_ming import reforge  # noqa: E402
from forge_ming.native import alpha, protocol  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""))


def family_now():
    return families.describe(comfy.supported_models.MingImage({"image_model": "ming_image"}))


check("reforge.available()", reforge.available())
problems = reforge.check()
check("reforge.check() finds nothing missing", not problems, "; ".join(problems))
check("before apply: no reference field for Ming-Image", not family_ui.takes_references(family_now()))
reforge.apply()
reforge.apply()
family = family_now()
check("recipe registered once, on by default", (family_hints.HINTS[reforge.FAMILY].get("recipes") or ()).count(reforge.RECIPE) == 1 and reforge.RECIPE in family.defaults.get("recipes", {}))
check("reForge shows its Reference images field for it", family_ui.takes_references(family))
p = types.SimpleNamespace(variant_recipes=None, variant_recipe=None, recipes=None)
active = native_pipeline.active(p, family, "encode")
check("the native path runs the recipe", active and active[0][1] is reforge.text_encode_ming_edit, str(active))

# the real ComfyUI Ming-Image tokenizer, with the tokenizer.json the extension ships for Forge Neo
from comfy.text_encoders.ming_image import MingImageTokenizer  # noqa: E402

with open(os.path.join(EXT, "forge_ming", "native", "huggingface", "ming-image", "tokenizer", "tokenizer.json"), "rb") as f:
    tok = MingImageTokenizer(tokenizer_data={"tokenizer_json": f.read()})


class RecordingClip:
    def tokenize(self, text, **kw):
        self.text, self.kw = text, kw
        out = tok.tokenize_with_weights(text, **kw)
        self.tokens = [t for batch in out["ming_image"] for t in batch]
        return out

    def encode_from_tokens_scheduled(self, tokens):
        return [[torch.zeros(1, 4, 8), {}]]

    def images_in(self):
        return sum(1 for t, *_ in self.tokens if isinstance(t, dict) and t.get("type") == "image")


class FakeVae:
    def __init__(self):
        self.shapes = []

    def encode(self, x):
        self.shapes.append(tuple(x.shape))
        return torch.zeros(1, 16, 1, x.shape[1] // 8, x.shape[2] // 8)


reforge.set_generation(types.SimpleNamespace(width=1024, height=768, is_hr_pass=False))
clip, vae = RecordingClip(), FakeVae()
photo = torch.rand(1, 900, 1200, 4)
cond = reforge.text_encode_ming_edit(clip, "make the car red", vae=vae, image1=photo, image2=torch.rand(1, 512, 512, 3))
check("edit: both pictures go to the vision encoder", clip.images_in() == 2, f"{clip.images_in()} image tokens")
check("edit: the vision encoder gets them as they are (RGB)", all(x.shape[-1] == 3 for x in clip.kw["images"]) and tuple(clip.kw["images"][0].shape[1:3]) == (900, 1200))
check("edit: reference frames at the result's size", vae.shapes == [(1, 768, 1024, 3), (1, 768, 1024, 3)], str(vae.shapes))
check("edit: reference latents on the conditioning", len(cond[0][1].get("reference_latents", [])) == 2)

# a Ming layout (canvas settings and layers), as sd-dynamic-prompts leaves it: every brace taken out
layout = {"canvas_settings": {"aspect_ratio": "1:1, 1024 x 1024 px", "image_style": "Flat vector poster."},
          "layers": [{"description": "Cream paper background.", "coordinates": "cx: 0.500, cy: 0.500, w: 1.000, h: 1.000", "color_specs": ["#F4EBD9"]},
                     {"description": "A red circle.", "coordinates": "cx: 0.500, cy: 0.450, w: 0.400, h: 0.400", "color_specs": ["#D62828"]}]}
compact = json.dumps(layout, separators=(",", ":"), ensure_ascii=False)
stripped = compact.replace("{", "").replace("}", "")
batch = types.SimpleNamespace(prompts=[stripped, "plain words"], hr_prompts=[stripped])
reforge.repair_prompts(batch)
fixed = batch.prompts[0]
check("layout braces put back after sd-dynamic-prompts", fixed == compact, fixed[:90])
check("plain prompts unchanged, hires prompts repaired too", batch.prompts[1] == "plain words" and batch.hr_prompts[0] == fixed)
reforge.set_generation(types.SimpleNamespace(width=1024, height=768, is_hr_pass=True, hr_upscale_to_x=1536, hr_upscale_to_y=1152))
check("hires pass: the hires size", reforge.pass_size() == (1536, 1152))

# the # colors, which reForge's prompt comments always cut, with a LoRA tag and the transparency phrase around them
pretty = json.dumps(layout, indent=1, ensure_ascii=False)
for name, written in (("compact", compact), ("one key per line", pretty), ("with a LoRA tag in front", "<lora:some_style:0.8>\n" + pretty)):
    processed = reforge._EXTRA_NETWORK.sub("", re.sub(r"[^\S\n]*(#|//).*", "", written))
    batch = types.SimpleNamespace(prompt=written, prompts=[processed, alpha.transparent(processed)], hr_prompts=None)
    reforge.repair_prompts(batch)
    plain, clear = batch.prompts
    check(f"layout colors back after the prompt comments, {name}", "#F4EBD9" in plain and "#D62828" in plain and json.loads(plain) == layout, plain[-60:])
    check(f"... and after the transparency phrase, {name}", clear.startswith(alpha.DEFAULT) and json.loads(alpha.split(clear)[1]) == layout)

# hires fix: reForge cuts the comments out of hr_prompt itself too
cut = re.sub(r"(#.*(\n|$))", "\n", pretty)
batch = types.SimpleNamespace(prompt="a cat", prompts=["a cat"], hr_prompt=cut, hr_prompts=[cut], unstripped_all_hr_prompts=[pretty])
reforge.repair_prompts(batch)
check("layout colors back in a hires prompt of its own", json.loads(batch.hr_prompts[0]) == layout and batch.prompts == ["a cat"])
batch = types.SimpleNamespace(prompt=["a cat", pretty], prompts=[cut], batch_size=1, iteration=1, hr_prompts=None)
reforge.repair_prompts(batch)
check("a list of prompts: each batch gets its own", json.loads(batch.prompts[0]) == layout)

# the Ming schedule type: upstream's grid, with the shift of the size or the user's
import comfy.samplers  # noqa: E402
from modules import sd_schedulers  # noqa: E402

check("Ming listed once in the schedule types", [x.label for x in sd_schedulers.schedulers].count("Ming") == 1 and "Ming" in native_pipeline.schedulers())
check("family defaults: Euler, Ming, 12 steps, CFG 1", {k: family.defaults.get(k) for k in reforge.DEFAULTS} == reforge.DEFAULTS)
check("reForge prefers it for Ming-Image", family_controls.preferred_sampler(family, family_controls.native_choices(family) if hasattr(family_controls, "native_choices") else (["Euler"], ["Simple", "Ming"]))[1] == "Ming")


def grid(width, height, shift):
    reforge.set_generation(types.SimpleNamespace(width=width, height=height, is_hr_pass=False))
    return comfy.samplers.calculate_sigmas(types.SimpleNamespace(shift=shift), "ming", 12)


base = reforge.family_shift()
check("1024x1024 and up: shift e^1.35", torch.allclose(grid(1024, 1024, base), protocol.schedule(12, math.exp(1.35))) and torch.equal(grid(2048, 2048, base), grid(1024, 1024, base)))
check("smaller pictures: a lower shift", torch.allclose(grid(512, 512, base), protocol.schedule(12, protocol.dynamic_shift(64, 64))) and not torch.allclose(grid(512, 512, base), grid(1024, 1024, base)))
check("a shift set by the user is used", torch.allclose(grid(1024, 1024, 6.0), protocol.schedule(12, 6.0)))

# pictures: reForge decodes RGBA
from PIL import Image  # noqa: E402

decoded = Image.new("RGBA", (256, 256), (10, 20, 30, 0))
decoded.paste((200, 30, 30, 255), (64, 64, 192, 192))
white, clear = reforge.finish_picture(decoded, False), reforge.finish_picture(decoded, True)
check("not asked for: RGB on white", white.mode == "RGB" and white.getpixel((0, 0)) == (255, 255, 255) and white.getpixel((128, 128)) == (200, 30, 30))
check("asked for: RGBA with its alpha", clear.mode == "RGBA" and clear.getpixel((0, 0))[3] == 0 and clear.getpixel((128, 128)) == (200, 30, 30, 255))
check("asked for but opaque: RGB", reforge.finish_picture(Image.new("RGBA", (64, 64), (1, 2, 3, 255)), True).mode == "RGB")

# an edit's starting noise
import comfy.sample  # noqa: E402


def noise_with(pictures):
    p = types.SimpleNamespace(_reference_pixels=pictures)
    reforge.set_generation(p)
    reforge.before_sampling(p)
    return comfy.sample.prepare_noise(torch.zeros(1, 16, 1, 16, 16), 42)


photo = torch.rand(1, 32, 32, 3)
reforge.set_generation(None)
usual = comfy.sample.prepare_noise(torch.zeros(1, 16, 1, 16, 16), 42)
edit = noise_with([photo])
check("an edit: the noise shuffled, the same each time", not torch.equal(edit, usual) and torch.equal(edit, noise_with([photo])))
check("another picture: another order", not torch.equal(edit, noise_with([torch.rand(1, 32, 32, 3)])))
check("no pictures: reForge's noise", torch.equal(usual, noise_with(None)))
reforge.set_generation(None)
check("after it: reForge's noise again", torch.equal(usual, comfy.sample.prepare_noise(torch.zeros(1, 16, 1, 16, 16), 42)))
print("\nRESULT:", "ALL PASS" if ok else "SOME FAILED")
