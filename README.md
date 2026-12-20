<!-- banner: add .github/banner.jpg, then restore
<p align="center">
  <img src=".github/banner.jpg" alt="Ming-Image for Forge Neo banner"/>
</p>
-->

# 🖼️ Ming-Image for Forge Neo

<div align="center">

[![Forge Neo](https://img.shields.io/badge/Forge-Neo-blue)](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)
[![reForge](https://img.shields.io/badge/reForge-Gradio_6-blue)](https://github.com/Panchovix/stable-diffusion-webui-reForge)
[![Gradio](https://img.shields.io/badge/Gradio-4.40_%7C_6-orange)](https://gradio.app/)
[![Ming-Image](https://img.shields.io/badge/Ming--Image-0.2%20Design-purple)](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design)
[![Version](https://img.shields.io/badge/Version-0.3.2-brightgreen)](https://github.com/eduardoabreu81/ming-image-forge-neo)
[![License](https://img.shields.io/badge/License-AGPL--3.0-green.svg)](LICENSE)

> **Extension for [Stable Diffusion WebUI Forge - Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo) and [reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge)**

</div>

Generate with **[Ming-Image](https://github.com/inclusionAI/Ming-Image)** by inclusionAI inside Forge Neo, with the checkpoint list, presets and Generate button you already know. You get posters and designs with sharp text, layouts written as JSON layers, edits from a reference picture, transparent PNGs, and, with the Layer checkpoint, a picture split into RGBA layers.

> [!Important]
> This extension requires an up-to-date **Forge Neo** (the `neo` branch) or **reForge**. On an older version it stays disabled and says so in the console. The WebUI itself keeps working as usual. On reForge it adds what reForge's own Ming-Image lacks: see [reForge](#-reforge).


---

## 📋 Table of Contents

- [What's New](#-whats-new)
- [Features](#-features)
- [reForge](#-reforge)
- [Installation](#-installation)
- [Recommended Settings](#%EF%B8%8F-recommended-settings)
- [Troubleshooting and FAQ](#-troubleshooting-and-faq)
- [Credits](#-credits)
- [License](#-license)

---

## 🆕 What's New

### v0.3.2 - Off reForge's Verified List

- **Off reForge's list of verified scripts** - the extension no longer adds itself to it, so reForge decides which scripts it has verified. reForge's notice about scripts not verified with a model family may name this extension again

### v0.3.1 - Edits With Any Seed

- **Edits no longer come out burned** - editing a picture with the seed and size that made it gave harsh contrast and black and white grain, on Forge Neo and on reForge. Any seed works now. Edits with the same seed and settings as before come out different; text-to-image pictures stay the same

### v0.3.0 - Runs On reForge

- **Works on reForge** - on [reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge) (Gradio 6), which runs Ming-Image itself, the extension adds what reForge lacks: editing with a picture in its **Reference images** field, the `#` colors of a layout, the **Ming** schedule type with the shift that fits the picture's size, and the **Transparent background** checkbox. Without the checkbox, pictures are saved on white instead of with whatever transparency the model happens to make
- **Generates again on the current Forge Neo** - since Forge Neo's update of December 13, every Ming-Image generation stopped with `set_shift() takes 2 positional arguments but 4 were given`. It works on the new Forge Neo and on older ones
- **A layout keeps its colors with a transparent background** - with **Transparent background** on, the `#` colors of a layout were lost and it came out in grays

Full version history: [Changelog](https://github.com/eduardoabreu81/ming-image-forge-neo/wiki/Changelog) on the wiki.

---

## 🎯 Features

### 🖼️ Native Generation

<p align="center"><img src=".github/images/calm-poster.jpg" alt="A minimalist poster: a red circle on cream paper with the word CALM in bold sans-serif" width="420"></p>
<p align="center"><sub>"A minimalist poster: a red circle on cream paper, the word CALM in bold sans-serif" - int8 checkpoint, 2048×2048, 12 steps</sub></p>

- Runs inside txt2img and img2img. No separate tab, no extra environment, no Forge Neo file changed
- Works with the Forge Neo model folders and the **VAE / Text Encoder** selector you already use
- 12 steps with no CFG pass, as upstream samples it: 36 s for a 2048×2048 picture with the int8 checkpoint on an A40, 45 s with the bf16 one
- Any size: 2048×2048 is upstream's default; 1024×1024 was used for the edits, the transparent picture and the layers
- The prompt token counter in the UI counts Ming-Image's own tokens

### 📐 Layout Prompts

<p align="center"><img src=".github/images/four-seasons-layout.jpg" alt="Four vertical panels of the same log cabin in spring, summer, autumn and winter, each labeled at the bottom" width="560"></p>
<p align="center"><sub>Ming-Image's own four-seasons layout prompt - bf16 checkpoint, 2048×2048</sub></p>

- Write the whole prompt as one JSON object: `canvas_settings` (aspect ratio, lighting, style) and a list of `layers`, from the background to the top, each with a `description`, its `coordinates` (`cx`, `cy`, `w`, `h` as shares of the picture), its `hierarchy_and_relation` to the others and its `color_specs` as hex colors
- Put the exact words of any text in quotes inside the description
- Forge Neo treats `#` and `//` as the start of a comment, and sd-dynamic-prompts removes `{ }` and cuts at `#`. Both would cut the hex colors out of the layout. The extension gives the model the layout as you wrote it: with Dynamic Prompts on and off we got byte-identical pictures, with the layer colors honored
- With the int8 checkpoint the four-seasons labels came out twice per panel; with bf16 they came out once, like upstream's picture. For layouts with text, use bf16 if your card has room
- [Layout JSON in the wiki](https://github.com/eduardoabreu81/ming-image-forge-neo/wiki/Layout-JSON)

### 🗂️ Layouts Drawn with Regional Boxes

<p align="center"><img src=".github/images/regional-boxes-layout.jpg" alt="A red circle above the word CALM on cream paper, drawn as three layers in Regional Boxes" width="360"></p>
<p align="center"><sub>Background, circle and text drawn as three boxes in Regional Boxes 0.6.0 - 1024×1024</sub></p>

- [Regional Boxes](https://github.com/eduardoabreu81/sd-regional-boxes-neo) 0.6.0 has a **Ming-Image** format: draw one box per layer, give each a description, a relation and colors, and **Write to prompt** writes the JSON
- **Auto** picks it with the **ming** preset or a checkpoint with "ming" in its name
- The layer order (▲ ▼) is written into the JSON, but in our test the model kept the text on top of the circle in both orders
- [Regional Boxes in the wiki](https://github.com/eduardoabreu81/ming-image-forge-neo/wiki/Regional-Boxes)

### ✏️ Editing with a Reference

<p align="center"><img src=".github/images/calm-poster.jpg" alt="The CALM poster" width="300"> <img src=".github/images/edit-relax.jpg" alt="The same poster with the word RELAX instead of CALM, the small text unchanged" width="300"></p>
<p align="center"><sub>"Change the word CALM to RELAX, keep everything else" - int8 checkpoint, 1024×1024</sub></p>

- In img2img, put the picture in, set **Denoising strength** to 1 and write the change as the prompt
- The rest of the picture stays, small text included. The int8 and bf16 checkpoints gave the same edit, and so did ComfyUI with the same files
- **Any seed works**, also the one that made the picture. With the same seed and size, an edit used to start from the very noise its picture grew from and came out burned (harsh contrast, black and white grain). The extension now shuffles the starting noise of every edit; the same seed and picture still give the same edit

<p align="center"><img src=".github/images/edit-same-seed.jpg" alt="A chef tossing vegetables over orange flames; the edit to blue flames and a white apron before, burned; and the same edit now, clean" width="900"></p>
<p align="center"><sub>"Make the flames bright blue and the apron white, keep everything else", with the seed that made the picture: the picture, the edit before version 0.3.1, and the edit now</sub></p>

- On by default: **Settings → Stable Diffusion → Ming-Image → [Ming-Image] Use the img2img picture as a reference image (editing)**. Turn it off for plain img2img
- **One reference picture only.** More can go in through **ImageStitch Integrated**, but with two the model copied the second picture and took only details from the first. ComfyUI did the same, so it is a limit of the model
- [Editing and References in the wiki](https://github.com/eduardoabreu81/ming-image-forge-neo/wiki/Editing-and-References)

### 🫥 Transparent Background

<p align="center"><img src=".github/images/transparent-apple.png" alt="A glossy red apple on a transparent background" width="320"></p>
<p align="center"><sub>"A glossy red apple, isolated" - 1024×1024, 25 s</sub></p>

- Ming-Image's autoencoder makes RGBA pictures. Tick **Transparent background (RGBA PNG)** in the **Ming-Image** section below the generation settings, and the PNG keeps its alpha channel
- The checkbox puts upstream's phrase `RGBA, 4-channel, transparent background` in front of the prompt. A prompt that already starts with one of upstream's transparency phrases turns it on too
- In our test, 82% of the background came out fully transparent, with a clean edge
- Without the checkbox, the picture is composited on white
- [Transparency in the wiki](https://github.com/eduardoabreu81/ming-image-forge-neo/wiki/Transparency)

### 🧅 Layers (Design-Layer)

<p align="center">
<img src=".github/images/layer-01.png" alt="Layer 1: the red circle with the word CALM, on transparency" width="180">
<img src=".github/images/layer-02.png" alt="Layer 2: the word CALM, on transparency" width="180">
<img src=".github/images/layer-03.png" alt="Layer 3: the word CALM again, on transparency" width="180">
<img src=".github/images/layer-04-background.jpg" alt="Layer 4: the empty cream paper with no circle" width="180">
</p>
<p align="center"><sub>The CALM poster split into 4 layers, from the front to the background - Design-Layer int8, 1024×1024</sub></p>

- Load the **Ming-Image 0.1 Design-Layer** checkpoint with its own text encoder and the **Ming-Image Layer** preset (**ming-layer** on an older Forge Neo)
- In img2img, put the picture in and write `Decompose this image into 4 layers.` An empty prompt asks for 5
- You get the composite, then layers 1 to N, each saved as an RGBA PNG (`-layer01.png`, `-layer02.png` ...)
- Denoising strength is always 1: the layers start from noise, as upstream does
- In our test the background came back clean under the circle; layers 2 and 3 both held the text. 211 s and 34.7 GiB of VRAM at the peak for 4 layers
- [Layers in the wiki](https://github.com/eduardoabreu81/ming-image-forge-neo/wiki/Layers)

### 🛡️ Safe by Design

- Changes no Forge Neo file. Remove the extension and everything is as it was
- Checks your Forge Neo at startup and stays disabled if something it needs is missing
- Says which file is missing under **VAE / Text Encoder** instead of failing with a generic error
- Warns in the console when the Design-Layer checkpoint and a Design text encoder (or the other way round) are loaded together
- Other models are not affected

---

## 🔁 reForge

The extension also runs on **[reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge)** (Panchovix, Gradio 6), which loads Ming-Image itself on ComfyUI's code. There the extension adds only what reForge lacks, without changing any reForge file:

- **[Editing](#%EF%B8%8F-editing-with-a-reference)** - put the picture in reForge's own **Reference images** field and write the change as the prompt. No img2img needed
- **Layout colors** - reForge always reads `#` as the start of a prompt comment, which cuts the hex colors out of a [layout](#-layout-prompts). The extension gives the model the layout as you wrote it, with sd-dynamic-prompts on too
- **The Ming schedule type** - upstream's schedule, with the shift that fits the picture's size. Pick it under **Schedule type**; a Shift you set yourself is used instead
- **[Transparent background](#-transparent-background)** - the same checkbox, in the **Ming-Image** section. Without it, pictures are saved on white: reForge alone saves whatever transparency the model happens to make, so an ordinary poster can come out with a see-through background

<p align="center"><img src=".github/images/reforge.jpg" alt="Four pictures from reForge: a STREET LEAGUE basketball poster without the extension, in navy and gray; the same layout with it, in the yellow, teal and red its hex colors ask for; the poster edited to a green jersey and the words FINAL NIGHT; and a skateboarder in mid-air on a transparent background" width="900"></p>
<p align="center"><sub>reForge, int8 checkpoint, 12 steps. From the left: a layout with <code>#</code> colors without the extension, the same layout with it, "change the jersey to bright green and the words STREET LEAGUE to FINAL NIGHT", and a transparent background</sub></p>

[Splitting a picture into layers](#-layers-design-layer) works on Forge Neo only.

---

## 📦 Installation

1. Open Forge Neo or reForge
2. Go to **Extensions** → **Install from URL**
3. Paste: `https://github.com/eduardoabreu81/ming-image-forge-neo`
4. Click **Install** and restart the WebUI
5. Download the files from [Comfy-Org/Ming-Image](https://huggingface.co/Comfy-Org/Ming-Image) and place them in the usual folders:

| Part | File | Size | Folder |
| :--- | :--- | ---: | :--- |
| Ming-Image 0.2 Design | `ming_image_0.2_design_bf16` - or `ming_image_0.2_design_int8_convrot` for half the size | 12.3 GB / 6.2 GB | `models/Stable-diffusion` |
| Ling-mini-2.0 text encoder | `ming_image_0.2_ling_mini_2.0_int8_convrot` - or `..._w4a8` for less VRAM | 19.5 GB / 12.8 GB | `models/text_encoder` |
| Autoencoder | `ming_image_vae_bf16` | 0.25 GB | `models/VAE` |

For layers, also download the Design-Layer pair (they work only together):

| Part | File | Size | Folder |
| :--- | :--- | ---: | :--- |
| Ming-Image 0.1 Design-Layer | `ming_image_0.1_design_layer_int8_convrot` | 6.2 GB | `models/Stable-diffusion` |
| Its text encoder | `ming_image_0.1_ling_mini_2.0_layer_int8_convrot` | 19.5 GB | `models/text_encoder` |

6. Restart the WebUI, so the new text encoder shows up in the list
7. On Forge Neo, pick the **Ming-Image** UI preset (or **Ming-Image Layer**; **ming** and **ming-layer** on an older Forge Neo), the checkpoint, and the text encoder and autoencoder under **VAE / Text Encoder**. On reForge, pick the checkpoint, the **SD VAE** and the **Text Encoder** at the top of the page

> [!Note]
> Tested on an NVIDIA A40 (48 GB) with the 0.2 Design checkpoint in bf16 and int8, both 0.2 text encoders (int8 and W4A8), and the Design-Layer pair in int8. The highest VRAM peak was 34.7 GiB, so the files fit on a 48 GB card at once; smaller cards have not been tested. The 0.1 Design checkpoints and the bf16 Design-Layer files are recognized by the code but were not generated with. [Models in the wiki](https://github.com/eduardoabreu81/ming-image-forge-neo/wiki/Models)

---

## ⚙️ Recommended Settings

| Preset | Sampler | Schedule type | Steps | CFG | Shift |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Ming-Image** (**ming**) | Euler | Ming | 12 | 1 | automatic |
| **Ming-Image Layer** (**ming-layer**) | Euler | Ming | 12 | 3 | automatic |

- **CFG 1 means no CFG pass**, as upstream samples Ming-Image Design. Forge's CFG is upstream's guidance plus one: upstream's 2 for Design-Layer is Forge's 3
- Leave the **negative prompt** empty: the negative pass then reads the prompt's conditioning zeroed, as upstream does
- **Shift** follows the picture size, as upstream's pipeline does (about 3.86 from 1024×1024 up). The presets hide the Shift slider; show it (**Show Shift Slider** on the preset in Forge's **Preset Editor**, or **Show Shift Slider** on its page of **Settings** on an older Forge Neo) and its value is used instead
- **bf16 checkpoint** for layouts with text; **int8** when you need the room
- **W4A8 text encoder** when VRAM is short: up to about 6 GB less, a little worse lettering in our CALM test

[Settings and Controls in the wiki](https://github.com/eduardoabreu81/ming-image-forge-neo/wiki/Settings-and-Controls)

---

## 🔧 Troubleshooting and FAQ

**The extension does not show up, or Ming-Image checkpoints do not load.**
Look in the console for lines starting with `[Ming-Image]`. `native backend enabled` means all is well; `this Forge Neo is too old or too new for the extension` lists what is missing - update Forge Neo on the `neo` branch.

**"Ming-Image needs its Ling-mini-2.0 text encoder" or "needs its autoencoder".**
Select the text encoder and `ming_image_vae_bf16` under **VAE / Text Encoder**. New text encoder files appear in the list after a restart.

**The layers come out wrong, or the console warns about the text encoder.**
Design-Layer needs `ming_image_0.1_ling_mini_2.0_layer_int8_convrot`; the 0.2 Design checkpoint needs a 0.2 text encoder. The two pairs have the same keys, so only the file name tells them apart: keep Comfy-Org's names.

**"Ming-Image Design-Layer decomposes a picture".**
Design-Layer works only in img2img, with a picture.

**My layout's colors were ignored, or stray text appeared in a corner.**
The extension gives the model the layout as you wrote it when Forge's comments or sd-dynamic-prompts cut it, and the console says `layers JSON taken as written`. A wildcard or a variant inside the layout changes the prompt on purpose, so then the prompt is left as it came: keep `#` colors and wildcards apart.

**Labels appear twice in a layout.**
A known behavior of the int8 checkpoint in our test; the bf16 checkpoint wrote them once.

**My edit came out burned, with black and white grain.**
Update the extension: before v0.3.1 that happened to an edit with the seed and size that made its picture.

**Can I edit with two or more pictures?**
Not reliably: with two the model copied one of them, in ComfyUI too.

**A prompt ending in a number after a colon comes out burned or cut short.**
Forge Neo keeps A1111's composable prompt syntax: a prompt (or a part between uppercase `AND`s) that ends in `:<number>` is read as `text:weight`. Found with the SenseNova extension, where "...after 9:15" reached the model as "...after 9" with weight 15 and the picture burned; it is Forge's behavior, so it applies to every model, Ming-Image included - for example a prompt ending in `aspect ratio 16:9`. Add words after the number ("9:15 in the morning"). A layout JSON ends in `}`, so it is not affected, unless you put words ending in `:<number>` after it.

**Does it work on 24 GB or 16 GB cards?**
Not tested yet. The VRAM peaks on the A40 were 22.3 to 34.7 GiB.

More in [Troubleshooting](https://github.com/eduardoabreu81/ming-image-forge-neo/wiki/Troubleshooting) and [Bloopers](https://github.com/eduardoabreu81/ming-image-forge-neo/wiki/Bloopers).

---

## 📄 Credits

- **[Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)** by Haoming02 - the NextDiT and the Qwen2.5-VL vision tower this extension builds on
- **[Ming-Image](https://github.com/inclusionAI/Ming-Image)** by inclusionAI - the model, its reference pipeline, its layout format and the four-seasons example prompt
- **[ComfyUI](https://github.com/Comfy-Org/ComfyUI)** by comfyanonymous and Comfy-Org - the Ming-Image implementation the text encoder and DiT of this extension are ported from, and the [repacked files](https://huggingface.co/Comfy-Org/Ming-Image)
- **comfy-kitchen** by Comfy-Org - the INT8 ConvRot and W4A8 formats the experts are decoded from
- **[Regional Boxes](https://github.com/eduardoabreu81/sd-regional-boxes-neo)** - the panel that draws Ming-Image layouts

The code ported from ComfyUI is under the GNU General Public License v3.0; the code and assets from Ming-Image (sampling, the layout schema, the example prompt and the tokenizer) are under the MIT License; see [NOTICE](NOTICE). The Ming-Image weights are released by inclusionAI under the MIT License; this extension does not include them.

---

## 📜 License

AGPL-3.0 - see [LICENSE](LICENSE) and [NOTICE](NOTICE)

---

<div align="center">

Made with ❤️ for the Stable Diffusion community

**[Report Bug](https://github.com/eduardoabreu81/ming-image-forge-neo/issues)** • **[Request Feature](https://github.com/eduardoabreu81/ming-image-forge-neo/issues)** • **[☕ Ko-fi](https://ko-fi.com/eduardoabreu81)**

<sub>More Forge Neo extensions at <a href="https://eduardoabreu81.github.io/">eduardoabreu81.github.io</a></sub>

</div>
