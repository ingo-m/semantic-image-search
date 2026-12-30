import os

import numpy as np
import pytest
import torch
from PIL import Image

from semantic_image_search import db
from semantic_image_search.imageio import load_image, thumb_relpath
from semantic_image_search.indexer import run_index
from semantic_image_search.scanner import FileInfo, diff, scan
from semantic_image_search.search import Filters, SearchIndex, parse_query


def test_scan_finds_images_and_skips_hidden_and_other_files(photo_root):
    found = scan(photo_root)
    assert sorted(found) == [
        "2020/trip/red.jpg",
        "2021/blue.jpg",
        "2021/broken.jpg",
        "2021/green.png",
    ]


def test_diff_detects_new_changed_deleted_and_known_failures():
    on_disk = {
        "a.jpg": FileInfo("a.jpg", 1, 10),  # unchanged
        "b.jpg": FileInfo("b.jpg", 2, 10),  # changed
        "c.jpg": FileInfo("c.jpg", 1, 10),  # new
        "d.jpg": FileInfo("d.jpg", 1, 10),  # failed before, unchanged
        "e.jpg": FileInfo("e.jpg", 1, 10),  # other model
    }
    indexed = {
        "a.jpg": (1, 10, "m"),
        "b.jpg": (1, 10, "m"),
        "e.jpg": (1, 10, "old"),
        "gone.jpg": (1, 10, "m"),
    }
    failed = {"d.jpg": (1, 10)}
    result = diff(on_disk, indexed, failed, "m")
    assert [f.relpath for f in result.to_index] == ["b.jpg", "c.jpg", "e.jpg"]
    assert result.deleted == ["gone.jpg"]
    assert result.unchanged == 1
    assert result.known_failures == 1


def test_load_image_applies_exif_rotation_and_reads_date(tmp_path):
    path = tmp_path / "rotated.jpg"
    img = Image.new("RGB", (60, 30), (255, 0, 0))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees when displayed
    exif.get_ifd(0x8769)[36867] = "2019:07:01 12:00:00"
    img.save(path, "JPEG", exif=exif.tobytes())
    loaded = load_image(path)
    assert loaded.image.size == (30, 60)
    assert (loaded.width, loaded.height) == (30, 60)
    assert loaded.taken_ts is not None


def test_load_image_flattens_transparency_on_white(tmp_path):
    path = tmp_path / "alpha.png"
    Image.new("RGBA", (10, 10), (0, 0, 0, 0)).save(path)
    loaded = load_image(path)
    assert loaded.image.mode == "RGB"
    assert loaded.image.getpixel((5, 5)) == (255, 255, 255)


def test_parse_query():
    assert parse_query('beach -people -"swimming pool"') == (
        "beach",
        ["people", "swimming pool"],
    )
    assert parse_query("red car") == ("red car", [])
    assert parse_query("-dog") == ("", ["dog"])
    assert parse_query("well-known car") == ("well-known car", [])


def test_index_then_search(config, embedder):
    stats = run_index(config, workers=0, embedder=embedder)
    assert stats.indexed == 3
    assert stats.failed == 1

    conn = db.connect(config.db_path)
    assert db.failed_files(conn).keys() == {"2021/broken.jpg"}
    for p in ["2020/trip/red.jpg", "2021/blue.jpg", "2021/green.png"]:
        assert (config.thumbs_dir / thumb_relpath(p)).exists()

    index = SearchIndex(conn, embedder.model_name, "cpu")
    assert len(index) == 3

    def top(query, filters=None):
        pos, *neg = embedder.encode_texts([query])
        total, hits = index.search_vectors(pos, None, 0, 10, filters)
        return total, [index.data.paths[h.row] for h in hits]

    assert top("blue")[1][0] == "2021/blue.jpg"
    assert top("red")[1][0] == "2020/trip/red.jpg"
    total, paths = top("red", Filters(folder="2021"))
    assert total == 2 and set(paths) == {"2021/green.png", "2021/blue.jpg"}
    assert top("red", Filters(folder="2020/trip"))[1] == ["2020/trip/red.jpg"]
    assert top("red", Filters(folder="2020/tr"))[0] == 0  # whole folder names only

    # Exclusions push matching images down.
    pos, neg = embedder.encode_texts(["blue", "green"])
    _, hits = index.search_vectors(pos, neg[None], 0, 10)
    assert index.data.paths[hits[-1].row] == "2021/green.png"

    # Image-to-image search leaves out the query image itself.
    red_id = int(index.ids[index.data.paths.index("2020/trip/red.jpg")])
    total, hits = index.similar(red_id)
    assert total == 2
    assert all(index.data.paths[h.row] != "2020/trip/red.jpg" for h in hits)

    # Browse: newest capture time first; date filters.
    _, hits = index.browse()
    assert index.data.paths[hits[-1].row] == "2020/trip/red.jpg"
    red_ts = index.data.taken_ts[index.data.paths.index("2020/trip/red.jpg")]
    total, hits = index.browse(filters=Filters(date_to=red_ts + 1))
    assert total == 1

    # Pagination.
    total, page = index.browse(offset=2, limit=5)
    assert total == 3 and len(page) == 1


def test_reindex_is_incremental(config, embedder, photo_root):
    run_index(config, workers=0, embedder=embedder)
    stats = run_index(config, workers=0, embedder=embedder)
    assert (stats.indexed, stats.failed, stats.deleted, stats.unchanged) == (0, 0, 0, 3)

    # Delete one image, change another, fix the broken one.
    os.remove(photo_root / "2021" / "blue.jpg")
    Image.new("RGB", (40, 40), (0, 0, 255)).save(photo_root / "2021" / "green.png")
    Image.new("RGB", (40, 40), (9, 9, 9)).save(
        photo_root / "2021" / "broken.jpg", "JPEG"
    )
    stats = run_index(config, workers=0, embedder=embedder)
    assert stats.deleted == 1
    assert stats.indexed == 2
    assert not (config.thumbs_dir / thumb_relpath("2021/blue.jpg")).exists()

    conn = db.connect(config.db_path)
    data = db.load_index(conn, embedder.model_name)
    assert sorted(data.paths) == [
        "2020/trip/red.jpg",
        "2021/broken.jpg",
        "2021/green.png",
    ]
    assert db.failed_files(conn) == {}
    # The changed green.png is now blue.
    vec = data.embeddings[data.paths.index("2021/green.png")].astype(np.float32)
    assert np.argmax(vec) == 2


def test_index_refuses_a_different_root(config, embedder, tmp_path):
    run_index(config, workers=0, embedder=embedder)
    other = tmp_path / "other"
    other.mkdir()
    config.photo_root = other
    try:
        run_index(config, workers=0, embedder=embedder)
    except SystemExit as e:
        assert "belongs to" in str(e)
    else:
        raise AssertionError("expected SystemExit")


def test_preprocessor_matches_hf_processor_formula():
    from semantic_image_search.imageio import Preprocessor

    pp = Preprocessor(size=(4, 4), mean=(0.5,) * 3, std=(0.5,) * 3, resample=2)
    out = pp(Image.new("RGB", (16, 16), (255, 0, 127)))
    assert out.shape == (3, 4, 4)
    assert np.allclose(out[0], 1.0) and np.allclose(out[1], -1.0)
    assert torch.is_tensor(torch.from_numpy(out))


def test_exclude_top_level_folders(config, embedder, photo_root):
    Image.new("RGB", (16, 16), (200, 0, 0)).save(photo_root / "loose.png")
    run_index(config, workers=0, embedder=embedder)
    index = SearchIndex(db.connect(config.db_path), embedder.model_name, "cpu")
    # 2021/broken.jpg does not load, so 2021 holds two indexed photos.
    assert index.top_folders() == [("", 1), ("2020", 1), ("2021", 2)]

    def paths(filters):
        total, hits = index.browse(filters=filters)
        return total, sorted(index.data.paths[h.row] for h in hits)

    assert paths(Filters(exclude_top=frozenset({"2021"}))) == (
        2,
        ["2020/trip/red.jpg", "loose.png"],
    )
    assert paths(Filters(exclude_top=frozenset({"2020", "2021", ""}))) == (0, [])
    # Unknown names are ignored; combines with the path filter.
    assert paths(Filters(exclude_top=frozenset({"nope"})))[0] == 4
    assert paths(Filters(folder="2021", exclude_top=frozenset({"2020"})))[0] == 2


def test_photo_root_is_remembered(config, embedder, photo_root):
    run_index(config, workers=0, embedder=embedder)
    config.photo_root = None
    stats = run_index(config, workers=0, embedder=embedder)
    assert stats.unchanged == 3 and stats.deleted == 0


def test_missing_photo_root_gives_a_helpful_error(config, embedder):
    config.photo_root = None
    with pytest.raises(SystemExit, match="No photo folder set"):
        run_index(config, workers=0, embedder=embedder)
