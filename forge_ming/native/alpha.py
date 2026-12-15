# Ming-Image support for Forge Neo
# Transparent output. Ming-Image's autoencoder is RGBA, and upstream asks for an alpha channel with one fixed phrase at
# the start of the prompt (README, "Transparent-background generation tip": exactly one of these, never combined).
# Forge carries RGB pictures only, so the engine keeps the decoded alpha aside (engine.last_alpha) and the script
# attaches it to each saved image, cleaned the way the Qwen-Image 2.1 extension does (lib_qwen21/alpha.py).
#
# No Forge import here: the tests run without it.

import numpy as np
from PIL import Image

# upstream's phrases, in its order; the checkbox writes the first English one
PHRASES = (
    "带透明通道，4通道RGBA图像",
    "透明背景，alpha通道，无底图",
    "抠图素材，背景alpha=0",
    "孤立主体，透明PNG图层",
    "不要白底，不要棋盘格，只要透明通道",
    "RGBA, 4-channel, transparent background",
    "isolated subject, alpha matte, no background",
    "cutout PNG, alpha=0 outside the object",
    "transparent canvas, not white, not checkerboard",
    "production RGBA layer for compositing",
)
DEFAULT = "RGBA, 4-channel, transparent background"

# an image whose alpha never drops below this stays RGB
OPAQUE = 250
# near-zero alpha is noise over undefined colour: cleared
FLOOR = 6
# small, nearly opaque islands of alpha in the background: an island below both limits is cleared
SPECK_AREA = 0.0003  # of the image
SPECK_RATIO = 0.01  # of the largest island


def split(text: str) -> tuple[str, str]:
    """(phrase, rest): the transparency phrase the prompt starts with ("" when none) and the prompt after it."""
    stripped = text.lstrip()
    for phrase in PHRASES:
        if stripped.startswith(phrase):
            return phrase, stripped[len(phrase):].lstrip(" \t\r\n,，;；")
    return "", text


def asks(text: str) -> bool:
    return bool(split(text)[0])


def transparent(prompt: str) -> str:
    """The prompt with upstream's phrase in front; one that already starts with a phrase is left as written."""
    if asks(prompt):
        return prompt
    body = prompt.strip()
    return f"{DEFAULT}, {body}" if body else DEFAULT


def join(phrase: str, rest: str) -> str:
    return f"{phrase}, {rest}" if phrase and rest else phrase or rest


def recover_layout(written, processed: str) -> str:
    """layout.recover_from_dynamic_prompts for a prompt that may start with a transparency phrase: the checkbox puts it
    in front after the prompt was written, so the layouts are compared without it and it stays in front."""
    from .layout import recover_from_dynamic_prompts

    if not isinstance(written, str):
        return processed
    phrase, body = split(processed)
    fixed = recover_from_dynamic_prompts(split(written)[1], body)
    return processed if fixed == body else join(phrase, fixed)


def remove_specks(a: np.ndarray) -> np.ndarray:
    try:
        import cv2
    except ImportError:
        return a
    count, labels, stats, _ = cv2.connectedComponentsWithStats((a > 0).astype(np.uint8), connectivity=8)
    if count <= 2:
        return a
    areas = stats[1:, cv2.CC_STAT_AREA]
    limit = min(SPECK_AREA * a.size, SPECK_RATIO * areas.max())
    specks = np.flatnonzero(areas < limit) + 1
    if specks.size == 0:
        return a
    return np.where(np.isin(labels, specks), 0, a).astype(np.uint8)


def clean(a: np.ndarray) -> np.ndarray | None:
    """The alpha (uint8, H x W) cleaned; None for an opaque picture, which stays RGB."""
    if int(a.min()) >= OPAQUE:
        return None
    a = a.copy()
    a[a < FLOOR] = 0
    return remove_specks(a)


def attach(image: Image.Image, alpha) -> Image.Image:
    """The saved picture with the decoded alpha ((1, H, W) or (H, W), 0..1) as its alpha channel: RGB when the alpha
    is opaque, or when the picture was resized after decoding (an upscaler) and it no longer lines up."""
    a = np.asarray(alpha, dtype=np.float32).reshape(alpha.shape[-2:])
    a = clean((np.clip(a, 0.0, 1.0) * 255.0).round().astype(np.uint8))
    if a is None or (a.shape[1], a.shape[0]) != image.size:
        return image
    rgba = image.convert("RGBA")
    rgba.putalpha(Image.fromarray(a, mode="L"))
    return rgba
