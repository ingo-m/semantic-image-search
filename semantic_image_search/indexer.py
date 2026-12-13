"""Index pipeline: scan -> decode (parallel workers) -> embed + thumbnail -> store."""

import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from . import db
from .config import Config
from .imageio import Preprocessor, load_image, save_thumbnail, thumb_relpath
from .scanner import FileInfo, diff, scan

# Decode JPEGs at a reduced scale, keeping both sides at least this large.
DECODE_MIN_SIZE = 448


@dataclass
class IndexStats:
    scanned: int = 0
    indexed: int = 0
    failed: int = 0
    deleted: int = 0
    unchanged: int = 0
    seconds: float = 0.0


class _ImageDataset(Dataset):
    def __init__(
        self,
        root: Path,
        thumbs_dir: Path | None,
        files: list[FileInfo],
        preprocess: Preprocessor,
    ):
        self.root = root
        self.thumbs_dir = thumbs_dir
        self.files = files
        self.preprocess = preprocess

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        info = self.files[i]
        h, w = self.preprocess.size
        try:
            loaded = load_image(self.root / info.relpath, min_size=DECODE_MIN_SIZE)
            if self.thumbs_dir is not None:
                dest = self.thumbs_dir / thumb_relpath(info.relpath)
                save_thumbnail(loaded.image, dest)
            pixels = self.preprocess(loaded.image)
            return dict(
                i=i,
                ok=True,
                error="",
                pixels=pixels,
                width=loaded.width,
                height=loaded.height,
                taken_ts=loaded.taken_ts if loaded.taken_ts is not None else -1.0,
            )
        except Exception as e:  # Any broken file is recorded and skipped.
            return dict(
                i=i,
                ok=False,
                error=f"{type(e).__name__}: {e}"[:500],
                pixels=np.zeros((3, h, w), np.float32),
                width=0,
                height=0,
                taken_ts=-1.0,
            )


def _collate(items):
    return dict(
        i=[it["i"] for it in items],
        ok=[it["ok"] for it in items],
        error=[it["error"] for it in items],
        pixels=torch.from_numpy(np.stack([it["pixels"] for it in items])),
        width=[it["width"] for it in items],
        height=[it["height"] for it in items],
        taken_ts=[it["taken_ts"] for it in items],
    )


def _worker_init(_):
    torch.set_num_threads(1)


class _Progress:
    """Progress on stderr (tqdm) or as JSON lines on stdout (for the server)."""

    def __init__(self, json_lines: bool):
        self.json_lines = json_lines
        self.bar = None

    def event(self, phase: str, done: int = 0, total: int = 0, **extra):
        if self.json_lines:
            msg = dict(phase=phase, done=done, total=total, **extra)
            print(json.dumps(msg), flush=True)
            return
        if phase == "embedding":
            if self.bar is None:
                self.bar = tqdm(total=total, unit="img", desc="Indexing")
            self.bar.n = done
            self.bar.refresh()
        else:
            if self.bar is not None:
                self.bar.close()
                self.bar = None
            details = ", ".join(f"{k}={v}" for k, v in extra.items())
            print(f"[{phase}] {details}", file=sys.stderr, flush=True)


def check_root(conn, root: Path) -> None:
    """Refuse to mix two photo folders in one index."""
    stored = db.get_meta(conn, "photo_root")
    if stored is None:
        db.set_meta(conn, "photo_root", str(root))
        conn.commit()
    elif Path(stored) != root:
        raise SystemExit(
            f"The index in this data folder belongs to {stored}, not {root}. "
            "Use another data folder (SIS_DATA_DIR) or delete the old one."
        )


def run_index(
    config: Config,
    batch_size: int = 64,
    workers: int | None = None,
    json_progress: bool = False,
    embedder=None,
) -> IndexStats:
    started = time.time()
    progress = _Progress(json_progress)
    root = config.photo_root.resolve()
    if not root.is_dir():
        raise SystemExit(f"Photo folder not found: {root}")

    conn = db.connect(config.db_path)
    check_root(conn, root)

    progress.event("scanning", root=str(root))
    on_disk = scan(root)
    changes = diff(
        on_disk,
        db.indexed_files(conn),
        db.failed_files(conn),
        config.model_name,
    )
    stats = IndexStats(
        scanned=len(on_disk), unchanged=changes.unchanged, deleted=len(changes.deleted)
    )
    progress.event(
        "scanned",
        files=len(on_disk),
        new_or_changed=len(changes.to_index),
        deleted=len(changes.deleted),
        skipped_broken=changes.known_failures,
    )

    if changes.deleted:
        db.delete_paths(conn, changes.deleted)
        for rel in changes.deleted:
            (config.thumbs_dir / thumb_relpath(rel)).unlink(missing_ok=True)
        conn.commit()

    if changes.to_index:
        if embedder is None:
            progress.event("loading_model", model=config.model_name)
            from .embedder import Embedder

            embedder = Embedder(config.model_name)
        workers = (
            workers if workers is not None else max(1, min(12, os.cpu_count() - 2))
        )
        dataset = _ImageDataset(
            root, config.thumbs_dir, changes.to_index, embedder.preprocess
        )
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            num_workers=workers,
            collate_fn=_collate,
            worker_init_fn=_worker_init,
            prefetch_factor=4 if workers else None,
            pin_memory=embedder.device == "cuda",
        )
        done = 0
        total = len(dataset)
        progress.event("embedding", done=0, total=total)
        for batch in loader:
            emb = embedder.encode_pixels(batch["pixels"]).half().cpu().numpy()
            rows, failures = [], []
            for j, i in enumerate(batch["i"]):
                info = changes.to_index[i]
                if not batch["ok"][j]:
                    failures.append(
                        (info.relpath, info.mtime_ns, info.size, batch["error"][j])
                    )
                    continue
                taken = batch["taken_ts"][j]
                rows.append(
                    db.ImageRow(
                        path=info.relpath,
                        mtime_ns=info.mtime_ns,
                        size=info.size,
                        width=batch["width"][j],
                        height=batch["height"][j],
                        taken_ts=taken if taken >= 0 else info.mtime_ns / 1e9,
                        model=config.model_name,
                        embedding=emb[j],
                    )
                )
            db.upsert_images(conn, rows)
            db.record_failures(conn, failures)
            conn.commit()
            stats.indexed += len(rows)
            stats.failed += len(failures)
            done += len(batch["i"])
            progress.event("embedding", done=done, total=total)

    # Lets a running server notice that it should reload the index.
    db.set_meta(conn, "generation", str(time.time()))
    conn.commit()
    conn.close()
    stats.seconds = time.time() - started
    progress.event(
        "done",
        indexed=stats.indexed,
        failed=stats.failed,
        deleted=stats.deleted,
        unchanged=stats.unchanged,
        seconds=round(stats.seconds, 1),
    )
    return stats
