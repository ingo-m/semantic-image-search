"""Paths and settings. Every value can be overridden with an environment variable."""

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# File types that get indexed. Videos and RAW files are skipped on purpose.
IMAGE_EXTENSIONS = frozenset(
    {
        ".jpg",
        ".jpeg",
        ".png",
        ".heic",
        ".heif",
        ".bmp",
        ".gif",
        ".webp",
        ".tif",
        ".tiff",
        ".psd",
    }
)

# Formats a browser cannot show directly; the server converts these to JPEG.
NON_BROWSER_EXTENSIONS = frozenset({".heic", ".heif", ".tif", ".tiff", ".psd"})


def _photo_root_from_env() -> Path | None:
    value = os.environ.get("SIS_PHOTO_ROOT")
    return Path(value).expanduser() if value else None


@dataclass
class Config:
    data_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("SIS_DATA_DIR", REPO_ROOT / "data")
        ).expanduser()
    )
    # None: use the folder stored in the index (see db.resolve_photo_root).
    photo_root: Path | None = field(default_factory=_photo_root_from_env)
    model_name: str = field(
        default_factory=lambda: os.environ.get(
            "SIS_MODEL", "google/siglip2-so400m-patch16-384"
        )
    )

    @property
    def db_path(self) -> Path:
        return self.data_dir / "index.sqlite"

    @property
    def thumbs_dir(self) -> Path:
        return self.data_dir / "thumbs"
