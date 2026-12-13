"""Find image files and work out what needs (re-)indexing."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from .config import IMAGE_EXTENSIONS


@dataclass(frozen=True)
class FileInfo:
    relpath: str
    mtime_ns: int
    size: int


def scan(root: Path) -> dict[str, FileInfo]:
    """All image files below root, keyed by path relative to root.

    Hidden files and folders (names starting with '.') are skipped.
    """
    found: dict[str, FileInfo] = {}
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            entries = list(os.scandir(current))
        except OSError:
            continue
        for entry in entries:
            if entry.name.startswith("."):
                continue
            try:
                if entry.is_dir(follow_symlinks=False):
                    stack.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=False):
                    if os.path.splitext(entry.name)[1].lower() not in IMAGE_EXTENSIONS:
                        continue
                    st = entry.stat(follow_symlinks=False)
                    if st.st_size == 0:
                        continue
                    rel = os.path.relpath(entry.path, root)
                    found[rel] = FileInfo(rel, st.st_mtime_ns, st.st_size)
            except OSError:
                continue
    return found


@dataclass
class ScanDiff:
    to_index: list[FileInfo] = field(default_factory=list)  # new or changed
    deleted: list[str] = field(default_factory=list)
    unchanged: int = 0
    known_failures: int = 0  # broken files skipped because they did not change


def diff(
    on_disk: dict[str, FileInfo],
    indexed: dict[str, tuple[int, int, str | None]],
    failed: dict[str, tuple[int, int]],
    model: str,
) -> ScanDiff:
    result = ScanDiff()
    for rel, info in on_disk.items():
        prev = indexed.get(rel)
        if prev is not None and prev == (info.mtime_ns, info.size, model):
            result.unchanged += 1
            continue
        if prev is None and failed.get(rel) == (info.mtime_ns, info.size):
            result.known_failures += 1
            continue
        result.to_index.append(info)
    result.deleted = [rel for rel in indexed if rel not in on_disk]
    result.deleted += [rel for rel in failed if rel not in on_disk]
    # Process in path order so an interrupted run leaves a tidy state.
    result.to_index.sort(key=lambda f: f.relpath)
    return result
