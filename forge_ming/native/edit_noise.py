# Ming-Image support for Forge Neo
# The starting noise of an edit. A picture grows from random noise, and the seed and the size decide that noise: an edit
# made with the seed and size that made its picture starts from the very noise the picture grew from. The model reads the
# match as detail and burns the edit: harsh contrast, black and white grain. So the noise of an edit is shuffled, in an
# order that follows from its reference pictures: any seed works, the same seed and pictures still give the same edit,
# and the edit of an edit is shuffled another way. The same fix as the SenseNova, Ideogram and Qwen-Image 2.1 extensions'.

import hashlib

import torch


def pictures_key(pictures, scale: float = 255.0) -> int:
    """A number that stands for an edit's reference pictures (tensors: pixels, or latents), 0 without any."""
    if not pictures:
        return 0
    digest = hashlib.sha256()
    for picture in pictures:
        whole = picture.detach().float().mul(scale).round().clamp(-32768, 32767).to(torch.int16)
        digest.update(whole.cpu().contiguous().numpy().tobytes())
    return (int.from_bytes(digest.digest()[:8], "little") >> 1) or 1


def shuffle(noise: torch.Tensor, key: int) -> torch.Tensor:
    """The noise with its positions in the order of key (each keeps its channels, so it stays Gaussian); 0 changes
    nothing."""
    if not key:
        return noise
    height, width = noise.shape[-2:]
    order = torch.randperm(height * width, generator=torch.Generator().manual_seed(key)).to(noise.device)
    return noise.flatten(-2)[..., order].reshape(noise.shape)
