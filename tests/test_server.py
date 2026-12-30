import io
import os

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from semantic_image_search.indexer import run_index
from semantic_image_search.server import _parse_date, create_app


@pytest.fixture
def client(config, embedder):
    run_index(config, workers=0, embedder=embedder)
    return TestClient(create_app(config, embedder=embedder))


def paths(resp):
    assert resp.status_code == 200, resp.text
    return [r["path"] for r in resp.json()["results"]]


def test_status_and_folders(client, photo_root):
    s = client.get("/api/status").json()
    assert s["images"] == 3
    assert s["root"] == str(photo_root)
    folders = {f["path"]: f["count"] for f in client.get("/api/folders").json()}
    assert folders == {"2020": 1, "2020/trip": 1, "2021": 2}


def test_server_uses_the_remembered_photo_root(config, embedder, photo_root):
    run_index(config, workers=0, embedder=embedder)
    config.photo_root = None
    client = TestClient(create_app(config, embedder=embedder))
    assert client.get("/api/status").json()["root"] == str(photo_root)


def test_text_search_and_browse(client):
    r = client.get("/api/search", params={"q": "blue"})
    assert r.json()["mode"] == "text"
    assert paths(r)[0] == "2021/blue.jpg"
    assert (
        paths(client.get("/api/search", params={"q": "green -blue"}))[0]
        == "2021/green.png"
    )

    r = client.get("/api/search")
    assert r.json()["mode"] == "browse" and r.json()["total"] == 3
    r = client.get("/api/search", params={"folder": "2021", "limit": 1, "offset": 1})
    assert r.json()["total"] == 2 and len(paths(r)) == 1
    r = client.get("/api/search", params={"date_from": "2021", "date_to": "2021-01"})
    assert paths(r) == ["2021/blue.jpg"]  # green.png has no EXIF date: file time
    assert client.get("/api/search", params={"date_from": "garbage"}).status_code == 400


def test_top_folders_and_exclusion(client):
    assert client.get("/api/top_folders").json() == [
        dict(name="2020", count=1),
        dict(name="2021", count=2),
    ]
    r = client.get("/api/search", params={"q": "red", "exclude_top": ["2020"]})
    assert r.json()["total"] == 2 and "2020/trip/red.jpg" not in paths(r)
    r = client.get("/api/search", params={"exclude_top": ["2020", "2021"]})
    assert r.json()["total"] == 0
    blue = client.get("/api/search", params={"q": "blue"}).json()["results"][0]
    r = client.get(f"/api/similar/{blue['id']}", params={"exclude_top": "2021"})
    assert paths(r) == ["2020/trip/red.jpg"]


def test_similar_and_upload(client):
    results = client.get("/api/search", params={"q": "red"}).json()["results"]
    red = results[0]
    r = client.get(f"/api/similar/{red['id']}")
    assert r.json()["total"] == 2 and red["path"] not in paths(r)
    assert client.get("/api/similar/999999").status_code == 404

    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (10, 10, 240)).save(buf, "PNG")
    token = client.post("/api/upload", content=buf.getvalue()).json()["token"]
    assert paths(client.get(f"/api/search_upload/{token}"))[0] == "2021/blue.jpg"
    assert client.post("/api/upload", content=b"nope").status_code == 400


def test_thumbnails_and_originals(client, photo_root):
    item = client.get("/api/search", params={"q": "red"}).json()["results"][0]
    r = client.get(item["thumb"])
    assert r.status_code == 200 and r.headers["content-type"] == "image/webp"
    assert "immutable" in r.headers["cache-control"]
    r = client.get(f"/api/image/{item['id']}")
    assert r.status_code == 200
    assert r.content == (photo_root / item["path"]).read_bytes()
    info = client.get(f"/api/info/{item['id']}").json()
    assert info["path"] == item["path"] and info["width"] == 64

    os.remove(photo_root / item["path"])
    assert client.get(f"/api/image/{item['id']}").status_code == 404


def test_index_change_is_picked_up(client, config, embedder, photo_root):
    Image.new("RGB", (20, 20), (200, 10, 10)).save(photo_root / "2021" / "new.png")
    run_index(config, workers=0, embedder=embedder)
    assert client.get("/api/status").json()["images"] == 4
    assert "2021/new.png" in paths(client.get("/api/search", params={"q": "red"}))


def test_index_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "<title>Photo search</title>" in r.text
    assert client.get("/static/app.js").status_code == 200


def test_parse_date_ranges():
    from datetime import datetime

    assert _parse_date("2020", end=False) == datetime(2020, 1, 1).timestamp()
    assert _parse_date("2020", end=True) == datetime(2021, 1, 1).timestamp()
    assert _parse_date("2020-12", end=True) == datetime(2021, 1, 1).timestamp()
    assert _parse_date("2020-02-28", end=True) == datetime(2020, 2, 29).timestamp()
    assert _parse_date("", end=True) is None
