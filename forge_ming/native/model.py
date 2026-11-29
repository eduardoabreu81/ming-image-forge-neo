# Ming-Image support for Forge Neo
# huggingface_guess registration, following the MOSS-Image and SenseNova extensions' model.py.

import os

import torch
from huggingface_guess.latent import LatentFormat
from huggingface_guess.model_list import BASE, ModelType

from . import checkpoints

# absolute path: the loader joins it with its own huggingface folder, and os.path.join keeps an absolute second part.
# Forge Neo turns features on by words in this path ("klein", "Wan", "PiD", "Anima", "Krea-2", "MOSS-Image",
# "Qwen-Image-2.1"); the folder name holds none, and the engine switches them all off anyway
CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "huggingface", "ming-image")
SHIFT = 3.857  # upstream's e^1.35, for 1024 x 1024 and larger


class MingLatent(LatentFormat):
    """Ming-Image's autoencoder (Qwen-Image / Wan 2.1 architecture, RGBA): z * 8.0064, no mean or std. Preview factors
    from ComfyUI's latent_formats.MingImage."""

    def __init__(self):
        self.latent_channels = 16
        self.scale_factor = 8.0064
        self.latent_rgb_factors = [
            [0.0028, 0.4359, 1.6986], [-0.3094, -0.3620, -0.0783], [0.9806, 0.5697, 0.1953],
            [1.0482, 1.0832, 0.4385], [0.0648, -0.0981, -0.2756], [0.8954, -0.0321, -0.2461],
            [-0.8438, -1.0825, -0.4071], [-0.4610, 0.2319, 0.1578], [-1.0171, -0.9257, -1.3410],
            [-0.6377, 0.1949, 0.2250], [0.0362, 0.6733, -0.0450], [-0.0530, 0.3718, 0.7762],
            [-0.9903, 0.2123, 0.4190], [-0.2607, -0.7047, -0.1375], [0.8319, 0.1645, 0.6854],
            [0.7366, 0.4105, 0.6899],
        ]
        self.latent_rgb_factors_bias = [-0.1048, -0.1049, -0.1874]
        self.taesd_decoder_name = None


class MingImage(BASE):
    huggingface_repo = CONFIG_DIR

    unet_config = {"image_model": checkpoints.IMAGE_MODEL}

    # rectified flow; the DiT reads 1 - sigma (times 1000 in its time embedder)
    sampling_settings = {"shift": SHIFT, "multiplier": 1.0}

    # Z-Image's (the same DiT)
    memory_usage_factor = 2.8
    supported_inference_dtypes = [torch.bfloat16, torch.float32]

    unet_extra_config = {}
    latent_format = MingLatent

    vae_key_prefix = ["vae."]
    text_encoder_key_prefix = ["text_encoders."]

    unet_target = "transformer"

    def clip_target(self, state_dict={}):
        # filled by patches._hook_additional_files from the file selected under VAE / Text Encoder
        return {f"{checkpoints.TE_NAME}.transformer": "text_encoder"}

    def model_type(self, state_dict):
        return ModelType.FLOW

    def process_unet_state_dict(self, state_dict):
        return state_dict


# the safetensors metadata of the file Forge's loader read last (patches._hook_metadata): detection only gets the
# state dict, and Design-Layer differs from Z-Image only by it
last_metadata: dict | None = None


def detect(state_dict: dict, key_prefix: str) -> dict | None:
    return checkpoints.detect(state_dict, key_prefix, metadata=last_metadata)
