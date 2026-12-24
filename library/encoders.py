"""Two independent vector spaces. Only load the requested one, from disk."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

MODELS = Path(__file__).resolve().parents[1] / "models"


def read_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


class Encoder:
    def __init__(self, name, device):
        path = MODELS / name
        if not (path / "model.safetensors").is_file():
            raise FileNotFoundError(f"缺少 {path / 'model.safetensors'}，请按 README 的“准备模型和数据”配置本地模型")
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
        self.model = AutoModel.from_pretrained(path, local_files_only=True,
                                               use_safetensors=True).to(self.device).eval()
        if name == "siglip2":
            from transformers import SiglipImageProcessor
            self.processor = SiglipImageProcessor.from_pretrained(path, local_files_only=True)

    def normalize(self, x):
        return self.torch.nn.functional.normalize(x.float(), dim=-1).cpu().numpy()

    def chunks(self, pages):
        # Slice original text using tokenizer offsets, preserving page numbers and Unicode.
        for number, text in pages:
            offsets = self.tokenizer(text, add_special_tokens=False, verbose=False,
                                     return_offsets_mapping=True)["offset_mapping"]
            for start in range(0, len(offsets), 256):
                end = min(start + 320, len(offsets))
                yield number, text[offsets[start][0]:offsets[end - 1][1]]
                if end == len(offsets):
                    break

    def text(self, strings, prefix="query"):
        result = []
        with self.torch.inference_mode():
            for start in range(0, len(strings), 32):
                inputs = self.tokenizer([f"{prefix}: {s}" for s in strings[start:start + 32]],
                                        padding=True, truncation=True, max_length=512,
                                        return_tensors="pt").to(self.device)
                states = self.model(**inputs).last_hidden_state
                mask = inputs.attention_mask.unsqueeze(-1)
                result.append(self.normalize((states * mask).sum(1) / mask.sum(1)))
        return np.concatenate(result)

    def images(self, images):
        with self.torch.inference_mode():
            pixels = self.processor(images=images, return_tensors="pt").pixel_values
            return self.normalize(self.model.get_image_features(pixel_values=pixels.to(self.device)))

    def description(self, query):
        with self.torch.inference_mode():
            ids = self.tokenizer([query.lower()], padding="max_length", max_length=64,
                                 truncation=True, return_tensors="pt").input_ids
            return self.normalize(self.model.get_text_features(input_ids=ids.to(self.device)))[0]
