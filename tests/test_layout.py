# Ming-Image support for Forge Neo
# The Figma-style JSON prompt with the braces sd-dynamic-prompts strips put back, character for character.

import json
import unittest
from pathlib import Path

from forge_ming.native.layout import restore_layout_json
from forge_ming.native.text_engine import MingTextEngine

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def strip(text: str) -> str:
    # what sd-dynamic-prompts leaves of a layout: every {x} read as a one-option variant, braces gone
    return text.replace("{", "").replace("}", "")


# upstream's example (assets/t2i_four_seasons_cabin_prompt.json): indented, with spaces
OFFICIAL = (FIXTURES / "four_seasons_prompt.json").read_text(encoding="utf-8")

# what Regional Boxes writes: compact, on one line
COMPACT = (
    '{"canvas_settings":{"aspect_ratio":"1:1, 1024 × 1024 px","ambient_lighting":"Soft diffuse daylight.",'
    '"image_style":"Flat vector poster."},"layers":[{"description":"Cream paper background.","coordinates":'
    '"cx: 0.500, cy: 0.500, w: 1.000, h: 1.000","hierarchy_and_relation":"Bottom layer; fills the canvas.",'
    '"color_specs":["#F4EBD9"]},{"description":"A red circle.","coordinates":"cx: 0.500, cy: 0.420, w: 0.500, '
    'h: 0.500","hierarchy_and_relation":"Above the background, centered.","color_specs":["#D23A2F","#A82A22"]},'
    '{"description":"The word \\"CALM\\" in bold black sans-serif.","coordinates":"cx: 0.500, cy: 0.850, w: 0.400, '
    'h: 0.100","hierarchy_and_relation":"Topmost; below the circle.","color_specs":["#111111"]}]}'
)


class TestRestoreLayout(unittest.TestCase):
    def test_compact_layout_comes_back_exactly(self):
        self.assertEqual(restore_layout_json(strip(COMPACT)), COMPACT)

    def test_official_example_comes_back(self):
        # indented: the same layout, though a brace may land on the other side of the line break it stood by
        restored = restore_layout_json(strip(OFFICIAL))
        self.assertEqual(json.loads(restored), json.loads(OFFICIAL))
        self.assertEqual(strip(restored), strip(OFFICIAL))

    def test_strings_with_json_characters_and_line_breaks(self):
        layout = {"canvas_settings": {"aspect_ratio": "16:9, 1920 × 1080 px", "image_style": 'A sign: "OPEN, 24h" [x]'},
                  "layers": [{"description": "Two lines: \"OPEN\n24h: [ok]\"", "coordinates":
                              "cx: 0.500, cy: 0.500, w: 1.000, h: 1.000", "hierarchy_and_relation": "a, b: c",
                              "color_specs": []},
                             {"description": "招牌", "coordinates": "cx: 0.250, cy: 0.250, w: 0.100, h: 0.100",
                              "color_specs": ["#FFFFFF"], "extra": {"note": "kept"}}]}
        for text in (json.dumps(layout), json.dumps(layout, ensure_ascii=False, separators=(",", ":"))):
            restored = restore_layout_json(strip(text))
            # a nested object inside a layer loses its braces for good only when it has one key, as here, and
            # then comes back as part of the layer: only the official four keys are guaranteed
            self.assertEqual(json.loads(restored)["layers"][0], layout["layers"][0])
            self.assertEqual(json.loads(restored)["canvas_settings"], layout["canvas_settings"])

    def test_layers_whose_keys_come_in_another_order(self):
        layout = ('{"canvas_settings":{"aspect_ratio":"1:1"},"layers":[{"coordinates":"cx: 0.5, cy: 0.5, w: 1, h: 1",'
                  '"description":"a","color_specs":["#000000"]},{"coordinates":"cx: 0.5, cy: 0.5, w: 0.5, h: 0.5",'
                  '"description":"b","color_specs":[]}]}')
        self.assertEqual(restore_layout_json(strip(layout)), layout)

    def test_only_layers_and_empty_layers(self):
        for layout in ('{"layers":[{"description":"a","coordinates":"cx: 0.5, cy: 0.5, w: 1, h: 1"}]}',
                       '{"canvas_settings":{"aspect_ratio":"1:1"},"layers":[]}',
                       '{"layers":[],"canvas_settings":{"image_style":"photo"}}'):
            self.assertEqual(restore_layout_json(strip(layout)), layout)

    def test_words_after_the_layout_stay_after_it(self):
        # the prompt as the engine sees it once Forge removed <lora:...>: the trigger word after the layout
        stripped = strip(COMPACT)
        for seen in (stripped + " trigger", stripped + ",,trigger,,", stripped + ", trigger, "):
            rebuilt, words = restore_layout_json(seen).rsplit(" ", 1)
            self.assertEqual(rebuilt, COMPACT, seen)
            self.assertEqual(words, "trigger", seen)
        self.assertEqual(restore_layout_json(stripped + ",,"), COMPACT)

    def test_other_prompts_are_left_alone(self):
        # an intact layout, words after it included, reaches the model as written
        for text in (COMPACT, OFFICIAL, COMPACT + " trigger", "A cat on a sofa.", "", '"layers": a cat',
                     '"canvas_settings":"aspect_ratio":"1:1"', '"layers":["description":"a"',
                     '"layers":"description":"a"', '"canvas_settings":{"aspect_ratio":"1:1"},"layers":[]',
                     '"summary":"caption":"x","items":[]'):
            self.assertEqual(restore_layout_json(text), text, text)


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


class TestTextEngine(unittest.TestCase):
    def test_stripped_prompt_reaches_the_model_as_written(self):
        engine = MingTextEngine(None, FakeTokenizer())
        self.assertEqual(engine.ids(strip(COMPACT)), engine.ids(COMPACT))
        self.assertEqual(engine.ids("  " + strip(COMPACT) + ", trigger "), engine.ids(COMPACT + " trigger"))
        self.assertNotEqual(engine.ids(strip(COMPACT)), engine.ids(strip(COMPACT).replace("CALM", "WILD")))


if __name__ == "__main__":
    unittest.main()


class TestDynamicPromptsComments(unittest.TestCase):
    """sd-dynamic-prompts also cuts each line at "#": the hex colors go. The prompt as written is used instead."""

    @staticmethod
    def dynamic_prompts(text):
        import re

        return re.sub(r"#[^\n]*", "", text.replace("{", "").replace("}", ""))

    def test_official_example_cut_at_its_colors_comes_back_whole(self):
        from forge_ming.native.layout import recover_from_dynamic_prompts

        seen = self.dynamic_prompts(OFFICIAL)
        self.assertNotIn("#A9C7D2", seen)
        self.assertEqual(recover_from_dynamic_prompts(OFFICIAL, seen), OFFICIAL)
        # with Forge's tags after the layout, as Regional Boxes writes them
        written = OFFICIAL + " <lora:x:1>"
        self.assertEqual(recover_from_dynamic_prompts(written, self.dynamic_prompts(written)), written)

    def test_the_transparency_phrase_stays_in_front(self):
        # the Transparent background checkbox puts it there after the prompt was written
        from forge_ming.native import alpha

        for written in (OFFICIAL, COMPACT, f"{alpha.DEFAULT}, {COMPACT}"):
            seen = self.dynamic_prompts(alpha.transparent(written))
            self.assertEqual(alpha.recover_layout(written, seen).strip(), alpha.transparent(written))
        self.assertEqual(alpha.recover_layout(OFFICIAL, self.dynamic_prompts(OFFICIAL)), OFFICIAL)
        self.assertEqual(alpha.recover_layout("a {red|blue} cat", "a red cat"), "a red cat")
        self.assertEqual(alpha.recover_layout(None, "x"), "x")

    def test_forge_comments_alone_braces_intact(self):
        # Forge's own "Enable comments" (A1111's strip_comments), sd-dynamic-prompts off
        import re

        from forge_ming.native.layout import recover_from_dynamic_prompts

        seen = re.sub(r"#[^\n]*(\n|$)", "\n", OFFICIAL)
        self.assertNotIn("#A9C7D2", seen)
        self.assertIn("{", seen)
        self.assertEqual(recover_from_dynamic_prompts(OFFICIAL, seen), OFFICIAL)

    def test_anything_else_dynamic_prompts_did_is_kept(self):
        from forge_ming.native.layout import recover_from_dynamic_prompts

        written = COMPACT + " {red|blue} trigger"
        processed = self.dynamic_prompts(COMPACT) + " blue trigger"
        self.assertEqual(recover_from_dynamic_prompts(written, processed), processed)
        # not a layout, or untouched: as it came
        self.assertEqual(recover_from_dynamic_prompts("a {red|blue} cat", "a red cat"), "a red cat")
        self.assertEqual(recover_from_dynamic_prompts(COMPACT, COMPACT), COMPACT)
        self.assertEqual(recover_from_dynamic_prompts(None, "x"), "x")


class TestForgeCommentRule(unittest.TestCase):
    def test_a_url_in_a_description_comes_back(self):
        import re

        from forge_ming.native.layout import recover_from_dynamic_prompts

        written = COMPACT.replace("Cream paper background.", "Cream paper, see https://example.com/paper.")
        seen = re.sub(r"[^\S\n]*(\#|\/\/).*", "", written)  # Forge Neo's strip_comments, one line
        self.assertEqual(recover_from_dynamic_prompts(written, seen), written)
