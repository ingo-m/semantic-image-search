"""Compare embedding models on a sample of the photo collection.

Embeds a random sample plus a folder of known positives (e.g. Fotos/keyboards),
then reports how well text queries retrieve the positives and saves contact
sheets of the top results for a few extra queries.

Usage:
    python scripts/compare_models.py --positives keyboards \
        --query "computer keyboard" --models google/siglip2-so400m-patch16-384 ...
"""

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from semantic_image_search.config import Config
from semantic_image_search.embedder import Embedder
from semantic_image_search.imageio import load_image
from semantic_image_search.indexer import _collate, _ImageDataset, _worker_init
from semantic_image_search.scanner import scan

EXTRA_QUERIES = [
    "dog",
    "sunset at the beach",
    "birthday cake",
    "snowy mountains",
    "a receipt or document",
    "people sitting around a table",
]


def contact_sheet(root: Path, paths: list[str], title: str, dest: Path, tile=200):
    cols = 6
    rows = (len(paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * tile + 30), "white")
    ImageDraw.Draw(sheet).text((8, 8), title, fill="black")
    for k, rel in enumerate(paths):
        img = load_image(root / rel, min_size=tile).image
        img.thumbnail((tile, tile))
        sheet.paste(img, ((k % cols) * tile, 30 + (k // cols) * tile))
    sheet.save(dest, quality=85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--positives", required=True, help="Folder below the photo root")
    ap.add_argument("--query", action="append", required=True)
    ap.add_argument("--sample", type=int, default=3000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    config = Config()
    root = config.photo_root
    if root is None:
        ap.error("Set the photo folder first: export SIS_PHOTO_ROOT=~/Pictures")
    files = scan(root)
    positives = sorted(
        f for f in files if f.startswith(args.positives.rstrip("/") + "/")
    )
    others = sorted(f for f in files if f not in set(positives))
    random.seed(0)
    chosen = positives + random.sample(others, args.sample)
    infos = [files[f] for f in chosen]
    pos_set = set(range(len(positives)))
    print(f"{len(positives)} positives, {len(infos)} images in total")
    args.out.mkdir(parents=True, exist_ok=True)

    for name in args.models:
        print(f"\n=== {name}")
        t = time.time()
        emb = Embedder(name)
        print(f"load {time.time() - t:.1f}s")
        loader = DataLoader(
            _ImageDataset(root, None, infos, emb.preprocess),
            batch_size=64,
            num_workers=12,
            collate_fn=_collate,
            worker_init_fn=_worker_init,
        )
        feats = []
        t = time.time()
        for batch in loader:
            feats.append(emb.encode_pixels(batch["pixels"]))
        torch.cuda.synchronize()
        secs = time.time() - t
        feats = torch.cat(feats)
        print(f"embedded {len(infos)} in {secs:.1f}s ({len(infos) / secs:.0f} img/s)")

        # GPU-only throughput, to see if decoding is the bottleneck.
        dummy = torch.randn(64, 3, *emb.preprocess.size)
        emb.encode_pixels(dummy)
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(5):
            emb.encode_pixels(dummy)
        torch.cuda.synchronize()
        print(f"GPU only: {5 * 64 / (time.time() - t):.0f} img/s")

        for q in args.query:
            scores = (feats @ emb.encode_texts([q]).T).squeeze(1).cpu().numpy()
            order = np.argsort(-scores)
            hits = np.array([i in pos_set for i in order])
            n = len(positives)
            ap_ = np.mean([hits[: k + 1].mean() for k in np.flatnonzero(hits)])
            print(
                f"  {q!r}: hits in top {n}: {hits[:n].sum()}/{n}, "
                f"top 50: {hits[:50].sum()}/{n}, AP {ap_:.3f}"
            )
        short = name.split("/")[-1]
        for q in [args.query[0]] + EXTRA_QUERIES:
            scores = (feats @ emb.encode_texts([q]).T).squeeze(1).cpu().numpy()
            top = np.argsort(-scores)[:12]
            dest = args.out / f"{short}__{q.replace(' ', '_')}.jpg"
            contact_sheet(root, [chosen[i] for i in top], f"{short}: {q}", dest)
        del emb
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
