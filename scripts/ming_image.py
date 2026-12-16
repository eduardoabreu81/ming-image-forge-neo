# Ming-Image support for Forge Neo
# Entry point: Forge Neo imports every scripts/*.py at startup, before the UI and before any model loads, which is
# when the model gets registered in the checkpoint list. Everything runs in the module scope; any failure leaves
# Forge Neo unchanged and says so in the console.

import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ENABLED = False  # Forge Neo: the extension's own Ming-Image engine
REFORGE = False  # reForge (Panchovix): reForge's own Ming-Image, with the extension's editing recipe (forge_ming/reforge.py)

try:
    from forge_ming import reforge

    if reforge.available():
        _problems = reforge.check()
        if _problems:
            reforge.report(_problems)
        else:
            reforge.apply()
            REFORGE = True
    else:
        from forge_ming.native import compat

        _problems = compat.check()
        if _problems:
            compat.report(_problems)
        else:
            from forge_ming.native import patches

            patches.apply()
            ENABLED = True
except Exception:
    print("[Ming-Image] failed to enable, the WebUI is unchanged:")
    traceback.print_exc()

INFOTEXT_TRANSPARENT = "Transparent background"
INFOTEXT_LAYERS = "Ming layers"

if REFORGE:
    import gradio as _gr
    from modules import scripts as _scripts

    class MingImageReforge(_scripts.Script):
        """reForge: tells the recipe and the schedule which generation runs (for the result's size), puts back what
        sd-dynamic-prompts and the prompt comments take out of a layout JSON, and the transparent background."""

        def title(self):
            return "Ming-Image"

        def show(self, is_img2img):
            return _scripts.AlwaysVisible

        def ui(self, is_img2img):
            with _gr.Accordion("Ming-Image", open=False):
                _gr.Markdown("Editing: put the picture in reForge's <b>Reference images</b> field and write the change as the prompt.")
                transparent = _gr.Checkbox(label="Transparent background (RGBA PNG)", value=False,
                                           elem_id=self.elem_id("transparent"))
            self.infotext_fields = [(transparent, INFOTEXT_TRANSPARENT)]
            return [transparent]

        def process(self, p, transparent=False, *args):
            p._ming_transparent = False
            if not reforge.is_ming(p):
                return
            from forge_ming.native import alpha

            if transparent:
                p.all_prompts = [alpha.transparent(x) for x in p.all_prompts]
                if getattr(p, "all_hr_prompts", None):
                    p.all_hr_prompts = [alpha.transparent(x) for x in p.all_hr_prompts]
            # a prompt that starts with one of upstream's phrases asks for it too
            p._ming_transparent = bool(transparent) or any(alpha.asks(x) for x in p.all_prompts)
            if p._ming_transparent:
                p.extra_generation_params[INFOTEXT_TRANSPARENT] = True

        def process_batch(self, p, *args, **kwargs):
            reforge.set_generation(p if reforge.is_ming(p) else None)
            if reforge.is_ming(p):
                reforge.repair_prompts(p)

        def process_before_every_sampling(self, p, *args, **kwargs):
            if reforge.is_ming(p):
                reforge.before_sampling(p)

        def postprocess_image(self, p, pp, *args):
            if reforge.is_ming(p):
                pp.image = reforge.finish_picture(pp.image, getattr(p, "_ming_transparent", False))

        def postprocess(self, p, processed, *args):
            reforge.set_generation(None)

if ENABLED:
    try:
        from forge_ming.native import presets

        presets.hook()  # Forge Neo's preset registry: on every load, since a UI reload clears the callbacks
    except Exception as e:
        print(f"[Ming-Image] could not add its UI presets: {e}")


def _ming_engine(p):
    if not ENABLED:
        return None
    from forge_ming.native.engine import MingImageEngine

    model = getattr(p, "sd_model", None)
    return model if isinstance(model, MingImageEngine) else None


def _layer_count(prompts) -> int:
    from forge_ming.native import protocol

    counts = [protocol.parse_layers(x) for x in prompts or [""]]
    if len(set(counts)) > 1:
        print(f"[Ming-Image] the prompts of one batch ask for {sorted(set(counts))} layers: making {counts[0]} for "
              "all of them")
    return counts[0]


try:
    import gradio as gr
    from modules import scripts

    class MingImageScript(scripts.Script):
        # Transparent background: upstream's phrase in front of the prompt, and the decoded alpha on the saved PNG.
        # References (editing) and Design-Layer: the engine's references go into the DiT right before sampling, and
        # Design-Layer's layers are added to the output (saved as RGBA PNGs) after the composite.
        sorting_priority = 18

        def title(self):
            return "Ming-Image"

        def show(self, is_img2img):
            return scripts.AlwaysVisible if ENABLED else False

        def ui(self, is_img2img):
            with gr.Accordion("Ming-Image", open=False):
                transparent = gr.Checkbox(label="Transparent background (RGBA PNG)", value=False,
                                          elem_id=self.elem_id("transparent"))
            self.infotext_fields = [(transparent, INFOTEXT_TRANSPARENT)]
            return [transparent]

        def process(self, p, transparent=False, *args):
            engine = _ming_engine(p)
            if engine is None:
                return
            from modules.processing import StableDiffusionProcessingImg2Img

            from forge_ming.native import alpha, protocol
            from forge_ming.native import engine as ming_engine

            img2img = isinstance(p, StableDiffusionProcessingImg2Img)
            # before Forge encodes the img2img picture (p.init), which the engine then keeps as a reference
            engine.begin(img2img)
            p._ming_layers = []
            if engine.is_layer:
                if not img2img:
                    raise RuntimeError(ming_engine.LAYER_NEEDS_PICTURE)
                # the layers start from noise, as upstream: a partial denoise would start them from the composite
                if getattr(p, "denoising_strength", 1.0) != 1.0:
                    print("[Ming-Image] Design-Layer: Denoising strength 1")
                    p.denoising_strength = 1.0
                p.all_prompts = [x if x.strip() else protocol.layer_prompt() for x in p.all_prompts]
                p.extra_generation_params[INFOTEXT_LAYERS] = _layer_count(p.all_prompts)

            if transparent:
                p.all_prompts = [alpha.transparent(x) for x in p.all_prompts]
                if getattr(p, "all_hr_prompts", None):
                    p.all_hr_prompts = [alpha.transparent(x) for x in p.all_hr_prompts]
            # a prompt that starts with one of upstream's phrases asks for it too
            engine.transparent = bool(transparent) or any(alpha.asks(x) for x in p.all_prompts)
            engine.last_alpha = None
            if engine.transparent:
                p.extra_generation_params[INFOTEXT_TRANSPARENT] = True

        def process_before_every_sampling(self, p, *args, **kwargs):
            engine = _ming_engine(p)
            if engine is None:
                return
            noise = kwargs.get("noise", None)
            if noise is None:
                return
            height, width = noise.shape[-2] * 8, noise.shape[-1] * 8
            engine.prepare_references(height, width)
            if not engine.is_layer:
                from forge_ming.native import edit_noise

                # an edit with the seed that made its picture (native/edit_noise.py)
                key = edit_noise.pictures_key(engine.forge_objects.unet.model.diffusion_model.ming_references, 64.0)
                if key:
                    changed = getattr(p, "modified_noise", None)
                    p.modified_noise = edit_noise.shuffle(noise if changed is None else changed, key)
                return
            # Design-Layer: N + 1 frames (the composite, then the layers); Forge made one, so the img2img start and
            # the noise get the other frames here (img2img's modified_noise replaces Forge's noise)
            from modules import rng

            frames = _layer_count(p.prompts) + 1
            init = getattr(p, "init_latent", None)
            if init is not None and init.ndim == 5 and init.shape[2] != frames:
                p.init_latent = init[:, :, :1].repeat(1, 1, frames, 1, 1)
            shape = (noise.shape[1], frames, noise.shape[-2], noise.shape[-1])
            fresh = rng.ImageRNG(shape, p.seeds, subseeds=p.subseeds, subseed_strength=p.subseed_strength,
                                 seed_resize_from_h=p.seed_resize_from_h,
                                 seed_resize_from_w=p.seed_resize_from_w).next()
            multiplier = getattr(p, "initial_noise_multiplier", 1.0)
            if multiplier != 1.0:
                fresh = fresh * multiplier
            p.modified_noise = fresh.to(device=noise.device, dtype=noise.dtype)

        def postprocess_batch(self, p, *args, **kwargs):
            engine = _ming_engine(p)
            if engine is None or engine.last_layers is None:
                return
            p._ming_layers = getattr(p, "_ming_layers", [])
            p._ming_layers.append((engine.last_layers, list(p.seeds), list(p.prompts)))
            engine.last_layers = None

        def postprocess_image(self, p, pp, *args):
            engine = _ming_engine(p)
            if engine is None or not engine.transparent or engine.last_alpha is None:
                return
            from forge_ming.native import alpha

            index = getattr(p, "batch_index", 0)
            if index < engine.last_alpha.shape[0]:
                pp.image = alpha.attach(pp.image, engine.last_alpha[index].numpy())

        def postprocess(self, p, processed, *args):
            # Design-Layer: layers 1..N of each picture after all the composites, saved as RGBA PNGs
            batches = getattr(p, "_ming_layers", None)
            if not batches or _ming_engine(p) is None:
                return
            from modules import images
            from modules.shared import opts

            from forge_ming.native import alpha

            save = bool(opts.samples_save) and not getattr(p, "do_not_save_samples", False)
            first = getattr(processed, "index_of_first_image", 0)
            picture = 0
            for layers, seeds, prompts in batches:
                for i in range(layers.shape[0]):
                    infotexts = processed.infotexts or [processed.info]
                    info = infotexts[min(first + picture, len(infotexts) - 1)]
                    for k in range(layers.shape[1]):
                        image = layer_image(layers[i, k], alpha)
                        if save:
                            images.save_image(image, p.outpath_samples, "", seeds[min(i, len(seeds) - 1)],
                                              prompts[min(i, len(prompts) - 1)], "png", info=info, p=p,
                                              suffix=f"-layer{k + 1:02d}")
                        processed.images.append(image)
                        processed.infotexts.append(info)
                    picture += 1
            p._ming_layers = []

    def layer_image(layer, alpha):
        """One decoded layer ((4, H, W) in [-1, 1]) as a picture: RGBA with its cleaned alpha, RGB when opaque."""
        import numpy as np
        from PIL import Image

        rgb = ((layer[:3].float().clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0).round().byte()
        image = Image.fromarray(np.ascontiguousarray(rgb.permute(1, 2, 0).numpy()), mode="RGB")
        if layer.shape[0] < 4:
            return image
        return alpha.attach(image, (layer[3].float() * 0.5 + 0.5).clamp(0.0, 1.0).numpy())

except Exception:
    print("[Ming-Image] the Ming-Image options are not available:")
    traceback.print_exc()
