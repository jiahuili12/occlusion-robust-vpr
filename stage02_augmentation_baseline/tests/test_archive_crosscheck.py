import hashlib
import json
from pathlib import Path
import sys
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_gsv import balanced_take, manifest_for, read_places
from verify_archive_subset import verify
from test_gsv_data import make_archive


def fixture_data(tmp_path):
    archive_path = tmp_path / "archive.zip"
    make_archive(archive_path)
    data = tmp_path / "data"
    data.mkdir()
    with zipfile.ZipFile(archive_path) as archive:
        eligible, members, _ = read_places(archive)
        dev, remaining = balanced_take(eligible, 3, 7)
        train, _ = balanced_take(remaining, 6, 8)
    manifests = {}
    for split, places in (("train", train), ("dev", dev)):
        manifest = manifest_for(places, split, data, archive_path, 7, {})
        manifest["source_mode"] = "official_public_zip_validated_byte_ranges"
        manifest["remote_archive_bytes"] = archive_path.stat().st_size
        manifest["selected_files"] = [{"member": c["member"], "bytes": members[c["member"]].file_size, "crc32": f"{members[c['member']].CRC:08x}"} for p in places for c in p["captures"]]
        manifests[split] = manifest
        (data / f"{split}_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (data / "remote_extraction_provenance.json").write_text(json.dumps({"official_archive_bytes": archive_path.stat().st_size, "train_fingerprint": manifests["train"]["manifest_fingerprint"], "dev_fingerprint": manifests["dev"]["manifest_fingerprint"]}), encoding="utf-8")
    (tmp_path / "gsv_asset_manifest.json").write_text(json.dumps({"path": str(archive_path), "bytes": archive_path.stat().st_size, "sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest()}), encoding="utf-8")
    return archive_path, data


def test_crosscheck_passes_without_modifying_manifests(tmp_path):
    archive, data = fixture_data(tmp_path)
    before = {p: p.read_bytes() for p in data.glob("*_manifest.json")}
    result = verify(archive, data, data / "audit.json", 36)
    assert result["status"] == "passed"
    assert result["selected_images_verified"] == 36
    assert result["selected_places_verified"] == 9
    assert all(p.read_bytes() == content for p, content in before.items())


def test_changed_crc_fails(tmp_path):
    archive, data = fixture_data(tmp_path)
    path = data / "train_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["selected_files"][0]["crc32"] = "00000000"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="CRC/size differ"):
        verify(archive, data, data / "audit.json", 36)
    assert not (data / "audit.json").exists()


def test_changed_identity_fails(tmp_path):
    archive, data = fixture_data(tmp_path)
    path = data / "train_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["places"][0]["place_key"] = "London:1234567"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        verify(archive, data, data / "audit.json", 36)


def test_wrong_count_and_protected_output_fail(tmp_path):
    archive, data = fixture_data(tmp_path)
    with pytest.raises(ValueError, match="Expected 37"):
        verify(archive, data, data / "audit.json", 37)
    with pytest.raises(ValueError, match="separate JSON"):
        verify(archive, data, data / "train_manifest.json", 36)
