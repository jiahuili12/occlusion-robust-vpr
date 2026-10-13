from pathlib import Path
import json
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from download_gsv import download


class Response:
    def __init__(self, status, payload, **headers):
        self.status_code = status
        self.payload = payload
        self.headers = {"Content-Type": "application/zip", **headers}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        yield self.payload


def test_resumes_valid_range_without_duplication(tmp_path, monkeypatch):
    content = b"PK\x03\x04" + b"testing payload"
    target = tmp_path / "archive.zip"
    target.with_suffix(".zip.part").write_bytes(content[:8])
    def get(url, headers, **kwargs):
        assert headers["Range"] == "bytes=8-"
        return Response(206, content[8:], **{"Content-Range": f"bytes 8-{len(content)-1}/{len(content)}"})
    monkeypatch.setattr("download_gsv.requests.get", get)
    result = download(target, expected_bytes=len(content))
    assert target.read_bytes() == content
    assert result["bytes"] == len(content)
    assert len(result["sha256"]) == 64


def test_ignored_range_restarts_instead_of_appending(tmp_path, monkeypatch):
    content = b"PK\x03\x04" + b"full payload"
    target = tmp_path / "archive.zip"
    target.with_suffix(".zip.part").write_bytes(b"old")
    monkeypatch.setattr("download_gsv.requests.get", lambda *a, **k: Response(200, content, **{"Content-Length": str(len(content))}))
    download(target, expected_bytes=len(content))
    assert target.read_bytes() == content


def test_wrong_range_fails_without_appending(tmp_path, monkeypatch):
    target = tmp_path / "archive.zip"
    partial = target.with_suffix(".zip.part")
    partial.write_bytes(b"PK\x03\x04")
    monkeypatch.setattr("download_gsv.requests.get", lambda *a, **k: Response(206, b"bad", **{"Content-Range": "bytes 2-9/10"}))
    with pytest.raises(ValueError, match="inconsistent"):
        download(target, expected_bytes=10)
    assert partial.read_bytes() == b"PK\x03\x04"


def test_html_and_changed_complete_archive_fail(tmp_path, monkeypatch):
    target = tmp_path / "archive.zip"
    monkeypatch.setattr("download_gsv.requests.get", lambda *a, **k: Response(200, b"<html>", **{"Content-Type": "text/html"}))
    with pytest.raises(ValueError, match="Expected a ZIP"):
        download(target, expected_bytes=6)
    target.write_bytes(b"PK\x03\x04xx")
    (tmp_path / "gsv_asset_manifest.json").write_text(json.dumps({"sha256": "wrong"}), encoding="utf-8")
    with pytest.raises(ValueError, match="differs"):
        download(target, expected_bytes=6)
