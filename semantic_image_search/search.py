"""In-memory exact search over all embeddings.

All vectors live in one (N, D) matrix on the GPU. A query is a single
matrix-vector product followed by top-k, which takes a few milliseconds for
100k images, so no approximate index is needed.
"""

import re
import sqlite3
import threading
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from . import db

# Weight of "-term" exclusions: score = sim(query) - weight * max sim(exclusions)
NEGATIVE_WEIGHT = 0.5

_TERM_RE = re.compile(r'(-?)"([^"]+)"|(-?)(\S+)')


def parse_query(text: str) -> tuple[str, list[str]]:
    """Split 'beach -people -"swimming pool"' into ('beach', ['people', ...]).

    Words prefixed with '-' (optionally quoted) are exclusions; everything
    else forms the positive query.
    """
    positive, negative = [], []
    for m in _TERM_RE.finditer(text):
        neg, term = (m.group(1), m.group(2)) if m.group(2) else (m.group(3), m.group(4))
        if neg and term:
            negative.append(term)
        elif term:
            positive.append(term)
    return " ".join(positive), negative


def top_folder(path: str) -> str:
    """Top-level folder of a path relative to the photo root ('' for root files)."""
    return path.split("/", 1)[0] if "/" in path else ""


@dataclass
class Filters:
    folder: str = ""  # Path prefix below the photo root, e.g. "2019" or "2019/Rom"
    date_from: float | None = None  # unix seconds, inclusive
    date_to: float | None = None  # unix seconds, exclusive
    # Top-level folders to leave out, e.g. {"2024", "Other"}.
    exclude_top: frozenset[str] = frozenset()


@dataclass
class Hit:
    row: int  # row in the in-memory index
    score: float


class SearchIndex:
    def __init__(self, conn: sqlite3.Connection, model_name: str, device: str):
        self.conn = conn
        self.model_name = model_name
        self.device = device
        self._lock = threading.RLock()  # Also guards the shared DB connection.
        self.generation = None
        self.reload()

    # Loading -------------------------------------------------------------

    def reload(self) -> None:
        with self._lock:
            generation = db.get_meta(self.conn, "generation")
            data = db.load_index(self.conn, self.model_name)
            dtype = torch.float16 if self.device == "cuda" else torch.float32
            self.data = data
            self.ids = data.ids
            self.row_of_id = {int(i): r for r, i in enumerate(data.ids)}
            self.paths_np = np.asarray(data.paths, dtype=object)
            self.taken = torch.from_numpy(data.taken_ts).to(self.device)
            tops = [top_folder(p) for p in data.paths]
            self.top_names = sorted(set(tops))
            code = {name: i for i, name in enumerate(self.top_names)}
            self.top_counts = Counter(tops)
            self.top_idx = torch.tensor(
                [code[t] for t in tops], dtype=torch.int64, device=self.device
            )
            self.emb = (
                torch.from_numpy(data.embeddings.astype(np.float32))
                .to(self.device)
                .to(dtype)
            )
            self._folder_mask.cache_clear()
            self.generation = generation

    def reload_if_changed(self) -> bool:
        with self._lock:
            if db.get_meta(self.conn, "generation") != self.generation:
                self.reload()
                return True
        return False

    def __len__(self) -> int:
        return len(self.ids)

    def top_folders(self) -> list[tuple[str, int]]:
        """(name, photo count) of every top-level folder, sorted by name."""
        return [(name, self.top_counts[name]) for name in self.top_names]

    # Filters -------------------------------------------------------------

    @lru_cache(maxsize=64)
    def _folder_mask(self, folder: str) -> torch.Tensor:
        prefix = folder.strip("/") + "/"
        mask = np.fromiter(
            (p.startswith(prefix) for p in self.data.paths), bool, len(self.data.paths)
        )
        return torch.from_numpy(mask).to(self.device)

    def _mask(self, filters: Filters | None) -> torch.Tensor | None:
        if filters is None:
            return None
        mask = None
        if filters.folder.strip("/"):
            mask = self._folder_mask(filters.folder.strip("/"))
        excluded = [
            i for i, name in enumerate(self.top_names) if name in filters.exclude_top
        ]
        if excluded:
            m = ~torch.isin(self.top_idx, torch.tensor(excluded, device=self.device))
            mask = m if mask is None else mask & m
        if filters.date_from is not None:
            m = self.taken >= filters.date_from
            mask = m if mask is None else mask & m
        if filters.date_to is not None:
            m = self.taken < filters.date_to
            mask = m if mask is None else mask & m
        return mask

    # Queries -------------------------------------------------------------

    def _rank(
        self,
        scores: torch.Tensor,
        offset: int,
        limit: int,
        filters: Filters | None,
        exclude_row: int | None = None,
    ) -> tuple[int, list[Hit]]:
        if scores.dtype != torch.float64:  # Capture times need double precision.
            scores = scores.float()
        mask = self._mask(filters)
        if exclude_row is not None:
            scores[exclude_row] = float("-inf")
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
            total = int(mask.sum())
        else:
            total = len(self)
        if exclude_row is not None and (mask is None or bool(mask[exclude_row])):
            total -= 1
        k = min(offset + limit, total)
        if k <= offset:
            return total, []
        values, rows = torch.topk(scores, k)
        values, rows = values[offset:].tolist(), rows[offset:].tolist()
        return total, [Hit(r, v) for r, v in zip(rows, values)]

    def search_vectors(
        self,
        positive: torch.Tensor,
        negatives: torch.Tensor | None = None,
        offset: int = 0,
        limit: int = 100,
        filters: Filters | None = None,
        exclude_row: int | None = None,
    ) -> tuple[int, list[Hit]]:
        """positive: (D,), negatives: (M, D); all L2-normalised."""
        with self._lock:
            if len(self) == 0:
                return 0, []
            scores = self.emb @ positive.to(self.device, self.emb.dtype)
            if negatives is not None and len(negatives):
                neg = self.emb @ negatives.to(self.device, self.emb.dtype).T
                scores = (
                    scores.float() - NEGATIVE_WEIGHT * neg.float().max(dim=1).values
                )
            return self._rank(scores, offset, limit, filters, exclude_row)

    def similar(
        self,
        image_id: int,
        offset: int = 0,
        limit: int = 100,
        filters: Filters | None = None,
    ) -> tuple[int, list[Hit]]:
        row = self.row_of_id.get(image_id)
        if row is None:
            raise KeyError(image_id)
        return self.search_vectors(
            self.emb[row], None, offset, limit, filters, exclude_row=row
        )

    def browse(
        self, offset: int = 0, limit: int = 100, filters: Filters | None = None
    ) -> tuple[int, list[Hit]]:
        """No query: newest photos first. The score is the capture time."""
        with self._lock:
            if len(self) == 0:
                return 0, []
            return self._rank(self.taken.clone(), offset, limit, filters)
