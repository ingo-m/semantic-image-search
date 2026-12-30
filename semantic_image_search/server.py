"""FastAPI backend: search API, thumbnails, originals and re-indexing."""

import io
import json
import os
import subprocess
import sys
import threading
import time
from collections import Counter
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import torch
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image

from . import db
from .config import NON_BROWSER_EXTENSIONS, Config
from .imageio import load_image, thumb_relpath
from .search import Filters, Hit, SearchIndex, parse_query

STATIC_DIR = Path(__file__).parent / "static"
MAX_PAGE = 500
# Converted originals (HEIC, TIFF, PSD) are capped at this size.
CONVERTED_MAX_SIDE = 2560


def _parse_date(value: str | None, end: bool) -> float | None:
    """'2019', '2019-06' or '2019-06-01' -> unix seconds.

    For the end of a range the whole year / month / day is included.
    """
    if not value or not value.strip():
        return None
    value = value.strip()
    for fmt, unit in (("%Y-%m-%d", "day"), ("%Y-%m", "month"), ("%Y", "year")):
        try:
            d = datetime.strptime(value, fmt)
        except ValueError:
            continue
        if end:
            if unit == "year":
                d = d.replace(year=d.year + 1)
            elif unit == "month":
                d = d.replace(year=d.year + d.month // 12, month=d.month % 12 + 1)
            else:
                d = datetime.fromordinal(d.toordinal() + 1)
        return d.timestamp()
    raise HTTPException(400, f"Bad date {value!r}; use YYYY, YYYY-MM or YYYY-MM-DD")


class Reindexer:
    """Runs the indexer in a child process and tracks its progress."""

    def __init__(self, config: Config, root: Path, on_done):
        self.config = config
        self.root = root
        self.on_done = on_done
        self.state = dict(running=False, phase="idle", done=0, total=0)
        self._lock = threading.Lock()

    def start(self) -> bool:
        with self._lock:
            if self.state["running"]:
                return False
            self.state = dict(running=True, phase="starting", done=0, total=0)
        threading.Thread(target=self._run, daemon=True).start()
        return True

    def _run(self):
        env = dict(
            os.environ,
            SIS_DATA_DIR=str(self.config.data_dir),
            SIS_PHOTO_ROOT=str(self.root),
            SIS_MODEL=self.config.model_name,
        )
        try:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "semantic_image_search",
                    "index",
                    "--json-progress",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                env=env,
            )
            for line in proc.stdout:
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self.state.update(msg, running=True)
            code = proc.wait()
            if code != 0:
                self.state.update(phase="error", error=f"Indexer exited with {code}")
        except Exception as e:
            self.state.update(phase="error", error=str(e))
        finally:
            self.state["running"] = False
            self.on_done()


def create_app(config: Config | None = None, embedder=None) -> FastAPI:
    config = config or Config()
    conn = db.connect(config.db_path)
    root = db.resolve_photo_root(conn, config.photo_root)
    if embedder is None:
        from .embedder import Embedder

        embedder = Embedder(config.model_name)

    index = SearchIndex(conn, config.model_name, embedder.device)
    folders_cache: dict = {}

    def folder_counts() -> list[dict]:
        key = index.generation
        if folders_cache.get("key") != key or "value" not in folders_cache:
            counts = Counter()
            for p in index.data.paths:
                parts = p.split("/")[:-1]
                for k in range(1, len(parts) + 1):
                    counts["/".join(parts[:k])] += 1
            folders_cache.update(
                key=key,
                value=[dict(path=f, count=c) for f, c in sorted(counts.items())],
            )
        return folders_cache["value"]

    reindexer = Reindexer(config, root, on_done=lambda: index.reload_if_changed())
    app = FastAPI(title="Semantic image search")

    @app.middleware("http")
    async def revalidate_page_files(request: Request, call_next):
        # The page and its scripts change with the code: always revalidate.
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @lru_cache(maxsize=256)
    def text_vectors(query: str) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        positive, negative = parse_query(query)
        texts = ([positive] if positive else []) + negative
        if not texts:
            return None, None
        vecs = embedder.encode_texts(texts)
        pos = vecs[0] if positive else None
        neg = vecs[1:] if positive else vecs
        return pos, neg

    def item(hit) -> dict:
        d = index.data
        r = hit.row
        image_id = int(d.ids[r])
        return dict(
            id=image_id,
            path=d.paths[r],
            score=round(float(hit.score), 4),
            width=int(d.width[r]),
            height=int(d.height[r]),
            taken=float(d.taken_ts[r]),
            thumb=f"/api/thumb/{image_id}?v={int(d.mtime_ns[r])}",
        )

    def filters(
        folder: str = "",
        date_from: str = "",
        date_to: str = "",
        exclude_top: list[str] = Query(default=[]),
    ) -> Filters:
        """Filter query parameters shared by all search endpoints."""
        return Filters(
            folder=folder or "",
            date_from=_parse_date(date_from, end=False),
            date_to=_parse_date(date_to, end=True),
            exclude_top=frozenset(exclude_top),
        )

    def respond(mode, started, total, hits, offset, **extra):
        return dict(
            mode=mode,
            total=total,
            offset=offset,
            took_ms=round((time.perf_counter() - started) * 1000, 1),
            results=[item(h) for h in hits],
            **extra,
        )

    def image_row(image_id: int) -> int:
        row = index.row_of_id.get(image_id)
        if row is None:
            raise HTTPException(404, "Unknown image")
        return row

    # Pages -----------------------------------------------------------------

    @app.get("/")
    def home():
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    # API -------------------------------------------------------------------

    @app.get("/api/status")
    def status():
        index.reload_if_changed()
        return dict(
            images=len(index),
            root=str(root),
            model=config.model_name,
            reindex=reindexer.state,
        )

    @app.get("/api/folders")
    def folders():
        return folder_counts()

    @app.get("/api/top_folders")
    def top_folders():
        index.reload_if_changed()
        return [dict(name=n, count=c) for n, c in index.top_folders()]

    @app.get("/api/search")
    def search(
        q: str = "",
        offset: int = Query(0, ge=0),
        limit: int = Query(200, ge=1, le=MAX_PAGE),
        f: Filters = Depends(filters),
    ):
        started = time.perf_counter()
        index.reload_if_changed()
        pos, neg = text_vectors(q.strip()) if q.strip() else (None, None)
        if pos is None and neg is None:
            total, hits = index.browse(offset, limit, f)
            return respond("browse", started, total, hits, offset)
        if pos is None:
            # Only exclusions: rank by dissimilarity to them.
            pos = -neg.mean(dim=0)
            neg = None
        total, hits = index.search_vectors(pos, neg, offset, limit, f)
        return respond("text", started, total, hits, offset)

    @app.get("/api/similar/{image_id}")
    def similar(
        image_id: int,
        offset: int = Query(0, ge=0),
        limit: int = Query(200, ge=1, le=MAX_PAGE),
        f: Filters = Depends(filters),
    ):
        started = time.perf_counter()
        image_row(image_id)
        total, hits = index.similar(image_id, offset, limit, f)
        return respond("similar", started, total, hits, offset)

    # Image embeddings of uploaded query images, keyed by a client token.
    uploads: dict[str, torch.Tensor] = {}

    @app.post("/api/upload")
    async def upload(request: Request):
        """Body: raw image bytes. Returns a token for /api/search_upload."""
        data = await request.body()
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
            img = img.convert("RGB")
        except Exception:
            raise HTTPException(400, "Could not read the image")
        vec = embedder.encode_images([img])[0]
        token = f"u{int(time.time() * 1000)}"
        uploads[token] = vec
        while len(uploads) > 20:
            uploads.pop(next(iter(uploads)))
        return dict(token=token)

    @app.get("/api/search_upload/{token}")
    def search_upload(
        token: str,
        offset: int = Query(0, ge=0),
        limit: int = Query(200, ge=1, le=MAX_PAGE),
        f: Filters = Depends(filters),
    ):
        started = time.perf_counter()
        vec = uploads.get(token)
        if vec is None:
            raise HTTPException(404, "Upload expired; drop the image again")
        total, hits = index.search_vectors(vec, None, offset, limit, f)
        return respond("upload", started, total, hits, offset)

    @app.get("/api/info/{image_id}")
    def info(image_id: int):
        row = image_row(image_id)
        return item(Hit(row, 0.0))

    @app.get("/api/thumb/{image_id}")
    def thumb(image_id: int):
        row = image_row(image_id)
        path = config.thumbs_dir / thumb_relpath(index.data.paths[row])
        if not path.exists():
            raise HTTPException(404, "Thumbnail missing; re-index")
        return FileResponse(
            path,
            media_type="image/webp",
            headers={"Cache-Control": "public, max-age=31536000, immutable"},
        )

    @app.get("/api/image/{image_id}")
    def image(image_id: int):
        row = image_row(image_id)
        path = root / index.data.paths[row]
        if not path.exists():
            raise HTTPException(404, "File no longer exists; re-index")
        if path.suffix.lower() not in NON_BROWSER_EXTENSIONS:
            return FileResponse(path, headers={"Cache-Control": "max-age=3600"})
        img = load_image(path, min_size=CONVERTED_MAX_SIDE).image
        img.thumbnail((CONVERTED_MAX_SIDE, CONVERTED_MAX_SIDE))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=90)
        return Response(
            buf.getvalue(),
            media_type="image/jpeg",
            headers={"Cache-Control": "max-age=3600"},
        )

    @app.post("/api/reveal/{image_id}")
    def reveal(image_id: int):
        """Show the file in the desktop file manager."""
        row = image_row(image_id)
        path = root / index.data.paths[row]
        uri = path.as_uri()
        try:
            subprocess.run(
                [
                    "gdbus",
                    "call",
                    "--session",
                    "--dest",
                    "org.freedesktop.FileManager1",
                    "--object-path",
                    "/org/freedesktop/FileManager1",
                    "--method",
                    "org.freedesktop.FileManager1.ShowItems",
                    f"['{uri}']",
                    "",
                ],
                check=True,
                capture_output=True,
                timeout=5,
            )
        except Exception:
            subprocess.Popen(
                ["xdg-open", str(path.parent)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        return dict(ok=True)

    @app.post("/api/reindex")
    def reindex():
        started = reindexer.start()
        return JSONResponse(dict(started=started, reindex=reindexer.state))

    return app
