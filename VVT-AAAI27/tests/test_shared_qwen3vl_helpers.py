\
import tempfile
import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from types import SimpleNamespace

import torch
from PIL import Image

from src.training.shared_qwen3vl_helpers import nll_loss


class DummyTokenizer:
    eos_token = "<eos>"
    pad_token = None
    pad_token_id = 0


class DummyProcessor:
    def __init__(self):
        self.tokenizer = DummyTokenizer()
        self.seen_images = None

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        text = ""
        for item in messages[0]["content"]:
            if item.get("type") == "text":
                text += item["text"]
        return "USER:" + text + "\nASSISTANT:"

    def __call__(self, text, images=None, padding=True, truncation=True,
                 max_length=128, return_tensors="pt"):
        self.seen_images = images
        encoded = []
        for value in text:
            length = max(2, min(len(value), max_length))
            encoded.append([1] * length)
        width = max(len(row) for row in encoded)
        input_ids = torch.zeros((len(encoded), width), dtype=torch.long)
        attention_mask = torch.zeros((len(encoded), width), dtype=torch.long)
        for i, row in enumerate(encoded):
            input_ids[i, :len(row)] = torch.tensor(row)
            attention_mask[i, :len(row)] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}


class DummyModel:
    def __call__(self, **batch):
        self.batch = batch
        return SimpleNamespace(loss=torch.tensor(0.25))


class SharedHelperTests(unittest.TestCase):
    def setUp(self):
        self.processor = DummyProcessor()
        self.model = DummyModel()
        self.args = SimpleNamespace(max_length=128, resize_long_edge=64)

    def test_text_only_nll(self):
        loss = nll_loss(
            self.model, self.processor,
            ["Translate into Hindi: hello"], ["नमस्ते"],
            None, self.args, torch.device("cpu")
        )
        self.assertTrue(torch.is_tensor(loss))
        self.assertEqual(float(loss), 0.25)
        self.assertNotIn("pixel_values", self.model.batch)

    def test_image_conditioned_nll(self):
        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "sample.png"
            Image.new("RGB", (100, 50), "white").save(image_path)
            loss = nll_loss(
                self.model, self.processor,
                ["Verify the visual claim."], ["SUPPORTED"],
                [str(image_path)], self.args, torch.device("cpu")
            )
            self.assertTrue(torch.is_tensor(loss))
            self.assertEqual(float(loss), 0.25)
            self.assertEqual(len(self.processor.seen_images), 1)
            self.assertEqual(self.processor.seen_images[0].size, (64, 32))


if __name__ == "__main__":
    unittest.main()
