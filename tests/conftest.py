import numpy as np
import pytest
import torch
from PIL import Image

from semantic_image_search.config import Config
from semantic_image_search.imageio import Preprocessor

COLOURS = {"red": (230, 20, 20), "green": (20, 200, 20), "blue": (20, 20, 230)}


class FakeEmbedder:
    """Embeds an image as its mean colour; knows the words red/green/blue."""

    model_name = "fake-model"
    device = "cpu"
    preprocess = Preprocessor(
        size=(8, 8), mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), resample=2
    )

    def encode_pixels(self, pixel_values):
        if isinstance(pixel_values, np.ndarray):
            pixel_values = torch.from_numpy(pixel_values)
        v = pixel_values.float().mean(dim=(2, 3))
        return torch.nn.functional.normalize(v, dim=-1)

    def encode_images(self, images):
        return self.encode_pixels(np.stack([self.preprocess(im) for im in images]))

    def encode_texts(self, texts):
        basis = {"red": [1, 0, 0], "green": [0, 1, 0], "blue": [0, 0, 1]}
        v = torch.tensor(
            [basis.get(t.lower(), [1, 1, 1]) for t in texts], dtype=torch.float32
        )
        return torch.nn.functional.normalize(v, dim=-1)


def save_jpeg_with_date(path, colour, date="2020:05:17 10:30:00", size=(64, 48)):
    img = Image.new("RGB", size, colour)
    exif = Image.Exif()
    exif.get_ifd(0x8769)[36867] = date
    img.save(path, "JPEG", exif=exif.tobytes())


@pytest.fixture
def photo_root(tmp_path):
    root = tmp_path / "photos"
    (root / "2020" / "trip").mkdir(parents=True)
    (root / "2021").mkdir()
    (root / ".hidden").mkdir()
    save_jpeg_with_date(root / "2020" / "trip" / "red.jpg", COLOURS["red"])
    save_jpeg_with_date(
        root / "2021" / "blue.jpg", COLOURS["blue"], date="2021:01:02 08:00:00"
    )
    Image.new("RGB", (40, 40), COLOURS["green"]).save(root / "2021" / "green.png")
    (root / "2021" / "broken.jpg").write_bytes(b"not really a jpeg")
    (root / "2021" / "notes.txt").write_text("ignored")
    Image.new("RGB", (8, 8)).save(root / ".hidden" / "skip.png")
    return root


@pytest.fixture
def config(tmp_path, photo_root):
    cfg = Config()
    cfg.data_dir = tmp_path / "data"
    cfg.photo_root = photo_root
    cfg.model_name = FakeEmbedder.model_name
    return cfg


@pytest.fixture
def embedder():
    return FakeEmbedder()
