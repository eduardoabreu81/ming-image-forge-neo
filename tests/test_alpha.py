# Ming-Image support for Forge Neo
# Transparent background: upstream's phrase in the prompt, and the decoded alpha on the saved picture.

import unittest

import numpy as np
from PIL import Image

from forge_ming.native import alpha
from forge_ming.native.text_engine import MingTextEngine


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


class TestPhrase(unittest.TestCase):
    def test_phrase_goes_in_front_once(self):
        self.assertEqual(alpha.transparent("a red apple"), "RGBA, 4-channel, transparent background, a red apple")
        self.assertEqual(alpha.transparent(""), alpha.DEFAULT)
        for phrase in alpha.PHRASES:
            prompt = f"{phrase} a red apple"
            self.assertEqual(alpha.transparent(prompt), prompt)
            self.assertTrue(alpha.asks(prompt))
        self.assertFalse(alpha.asks("a red apple on a transparent glass table"))

    def test_split_keeps_the_rest(self):
        self.assertEqual(alpha.split("抠图素材，背景alpha=0，一只猫"), ("抠图素材，背景alpha=0", "一只猫"))
        self.assertEqual(alpha.split("a cat"), ("", "a cat"))

    def test_stripped_layers_after_the_phrase_are_rebuilt(self):
        layers = ('{"canvas_settings":{"aspect_ratio":"1:1, 1024 × 1024 px"},"layers":[{"description":"A red apple.",'
                  '"coordinates":"cx: 0.500, cy: 0.500, w: 0.500, h: 0.500"}]}')
        engine = MingTextEngine(None, FakeTokenizer())
        stripped = layers.replace("{", "").replace("}", "")
        self.assertEqual(engine.ids(alpha.transparent(stripped)), engine.ids(alpha.transparent(layers)))
        # a plain prompt reaches the model exactly as written
        plain = "RGBA, 4-channel, transparent background a cat"
        self.assertIn(plain, "".join(map(chr, engine.ids(plain))))


class TestAttach(unittest.TestCase):
    def picture(self):
        return Image.new("RGB", (64, 48), (200, 10, 10))

    def test_subject_on_transparent_background(self):
        a = np.zeros((48, 64), np.float32)
        a[10:40, 10:50] = 1.0
        a[0, 0] = 0.01  # noise under the floor
        out = alpha.attach(self.picture(), a[None])
        self.assertEqual(out.mode, "RGBA")
        channel = np.asarray(out.getchannel("A"))
        self.assertEqual(channel[20, 20], 255)
        self.assertEqual(channel[0, 0], 0)
        self.assertEqual(out.getpixel((20, 20))[:3], (200, 10, 10))

    def test_opaque_or_resized_stays_rgb(self):
        self.assertEqual(alpha.attach(self.picture(), np.ones((1, 48, 64), np.float32)).mode, "RGB")
        self.assertEqual(alpha.attach(self.picture(), np.zeros((1, 96, 128), np.float32)).mode, "RGB")


if __name__ == "__main__":
    unittest.main()
