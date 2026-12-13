"""Robust image loading, model preprocessing and thumbnails."""

import hashlib
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile, ImageOps
from pillow_heif import register_heif_opener

register_heif_opener()
ImageFile.LOAD_TRUNCATED_IMAGES = True  # Salvage partially written files.
Image.MAX_IMAGE_PIXELS = None  # Large panoramas are legitimate photos.
warnings.filterwarnings("ignore", module="PIL")

EXIF_IFD = 0x8769
TAG_DATETIME_ORIGINAL = 36867
TAG_DATETIME = 306

# Thumbnails: the short side gets this many pixels, the long side is capped.
THUMB_SHORT_SIDE = 320
THUMB_MAX_LONG_SIDE = 960


@dataclass
class LoadedImage:
    image: Image.Image  # RGB, EXIF-rotated, possibly downscaled while decoding
    width: int  # original width after rotation
    height: int  # original height after rotation
    taken_ts: float | None  # EXIF capture time (unix seconds)


def _parse_exif_time(value) -> float | None:
    if not value:
        return None
    if isinstance(value, bytes):
        value = value.decode("ascii", errors="ignore")
    value = str(value).strip().replace("\x00", "")
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(value[:19], fmt).timestamp()
        except (ValueError, OverflowError, OSError):
            continue
    return None


def _taken_ts(img: Image.Image) -> float | None:
    try:
        exif = img.getexif()
    except Exception:
        return None
    try:
        ts = _parse_exif_time(exif.get_ifd(EXIF_IFD).get(TAG_DATETIME_ORIGINAL))
    except Exception:
        ts = None
    return ts if ts is not None else _parse_exif_time(exif.get(TAG_DATETIME))


def _to_rgb(img: Image.Image) -> Image.Image:
    if img.mode == "RGB":
        return img
    if img.mode in ("RGBA", "LA", "PA") or (
        img.mode == "P" and "transparency" in img.info
    ):
        rgba = img.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    if img.mode in ("I;16", "I;16B", "I;16L", "I"):
        # 16-bit greyscale (e.g. scans): scale down to 8 bit.
        arr = np.asarray(img, dtype=np.float32)
        top = float(arr.max()) or 1.0
        return Image.fromarray((arr * (255.0 / top)).astype(np.uint8)).convert("RGB")
    return img.convert("RGB")


def load_image(path: Path | str, min_size: int = 0) -> LoadedImage:
    """Open an image, rotate it upright and convert it to RGB.

    With min_size > 0, JPEGs are decoded at a reduced scale (Pillow's draft
    mode) that still keeps both sides >= min_size. This is several times faster
    than decoding full-resolution camera images.
    """
    with Image.open(path) as img:
        taken = _taken_ts(img)
        width, height = img.size
        if min_size and img.format == "JPEG":
            try:
                img.draft("RGB", (min_size, min_size))
            except Exception:
                pass
        # exif_transpose loads the image; keep the original orientation tag
        # to know whether width and height are swapped.
        try:
            orientation = img.getexif().get(0x0112, 1)
        except Exception:
            orientation = 1
        try:
            out = ImageOps.exif_transpose(img)
        except Exception:
            img.load()
            out = img.copy()
        out = _to_rgb(out)
    if orientation in (5, 6, 7, 8):
        width, height = height, width
    return LoadedImage(image=out, width=width, height=height, taken_ts=taken)


def make_thumbnail(img: Image.Image) -> Image.Image:
    w, h = img.size
    scale = min(THUMB_SHORT_SIDE / min(w, h), THUMB_MAX_LONG_SIDE / max(w, h), 1.0)
    if scale >= 1.0:
        return img.copy()
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return img.resize(size, Image.Resampling.LANCZOS)


def thumb_relpath(image_relpath: str) -> str:
    """Thumbnail file name for an image, stable across re-indexing."""
    digest = hashlib.sha1(image_relpath.encode("utf-8")).hexdigest()
    return f"{digest[:2]}/{digest[2:20]}.webp"


def save_thumbnail(img: Image.Image, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    make_thumbnail(img).save(tmp, "WEBP", quality=80, method=4)
    tmp.replace(dest)


@dataclass(frozen=True)
class Preprocessor:
    """Turns a PIL image into model input, matching the HF image processor.

    Kept as a plain picklable object so data loader workers can use it.
    """

    size: tuple[int, int]  # (height, width)
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    resample: int
    rescale_factor: float = 1.0 / 255.0

    @classmethod
    def from_hf(cls, image_processor) -> "Preprocessor":
        size = image_processor.size
        return cls(
            size=(size["height"], size["width"]),
            mean=tuple(image_processor.image_mean),
            std=tuple(image_processor.image_std),
            resample=int(image_processor.resample),
            rescale_factor=float(image_processor.rescale_factor),
        )

    def __call__(self, img: Image.Image) -> np.ndarray:
        h, w = self.size
        resized = img.resize((w, h), resample=Image.Resampling(self.resample))
        arr = np.asarray(resized, dtype=np.float32) * self.rescale_factor
        arr = (arr - np.asarray(self.mean, np.float32)) / np.asarray(
            self.std, np.float32
        )
        return np.ascontiguousarray(arr.transpose(2, 0, 1))
