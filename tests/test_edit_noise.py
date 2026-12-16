import torch

from forge_ming.native.edit_noise import pictures_key, shuffle


def test_an_edits_noise_is_shuffled_by_its_pictures():
    noise = torch.randn(2, 16, 1, 48, 64)
    first, second = torch.randn(1, 16, 1, 48, 64), torch.randn(1, 16, 1, 48, 64)
    key = pictures_key([first], 64.0)
    shuffled = shuffle(noise, key)
    assert shuffled.shape == noise.shape and abs(float((shuffled * noise).mean())) < 0.03
    assert torch.allclose(shuffled.sum(1).flatten(1).sort().values, noise.sum(1).flatten(1).sort().values)
    # reproducible with the same pictures, another order with others, untouched without any
    assert torch.equal(shuffled, shuffle(noise, pictures_key([first.clone()], 64.0)))
    assert len({key, pictures_key([second], 64.0), pictures_key([first, second], 64.0)}) == 3
    assert pictures_key([]) == 0 and shuffle(noise, 0) is noise
