"""SigLIP wrapper: image and text embeddings in one shared space."""

import threading

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor
from transformers.utils import logging as hf_logging

from .imageio import Preprocessor

hf_logging.set_verbosity_error()

# SigLIP text towers were trained on fixed-length, padded sequences.
TEXT_MAX_LENGTH = 64


def _features(out) -> torch.Tensor:
    # Newer transformers versions return a model output instead of a tensor.
    if isinstance(out, torch.Tensor):
        return out
    return out.pooler_output


class Embedder:
    def __init__(self, model_name: str, device: str | None = None):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = (
            AutoModel.from_pretrained(model_name, dtype=self.dtype)
            .to(self.device)
            .eval()
        )
        self.preprocess = Preprocessor.from_hf(self.processor.image_processor)
        self._lock = threading.Lock()  # Inference from several server threads.

    @torch.inference_mode()
    def encode_pixels(self, pixel_values: torch.Tensor | np.ndarray) -> torch.Tensor:
        """Batch of preprocessed images (B, 3, H, W) -> normalised (B, D)."""
        if isinstance(pixel_values, np.ndarray):
            pixel_values = torch.from_numpy(pixel_values)
        pixel_values = pixel_values.to(self.device, self.dtype, non_blocking=True)
        with self._lock:
            feats = _features(self.model.get_image_features(pixel_values=pixel_values))
        return torch.nn.functional.normalize(feats.float(), dim=-1)

    def encode_images(self, images: list[Image.Image]) -> torch.Tensor:
        batch = np.stack([self.preprocess(im) for im in images])
        return self.encode_pixels(batch)

    @torch.inference_mode()
    def encode_texts(self, texts: list[str]) -> torch.Tensor:
        """Texts -> normalised (B, D). SigLIP 2 expects lower-case text."""
        tokens = self.processor.tokenizer(
            [t.lower() for t in texts],
            padding="max_length",
            max_length=TEXT_MAX_LENGTH,
            truncation=True,
            return_tensors="pt",
        )
        tokens = {k: v.to(self.device) for k, v in tokens.items()}
        with self._lock:
            feats = _features(self.model.get_text_features(**tokens))
        return torch.nn.functional.normalize(feats.float(), dim=-1)
