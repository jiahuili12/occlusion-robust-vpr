"""Data-boundary tests: stable place splits, complete views, safe extraction."""
import csv
import io
from pathlib import Path
import sys
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_gsv import balanced_take, destination, prepare, read_places, safe_member


def make_archive(path):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for city in ["Boston", "London", "Paris"]:
            output = io.StringIO(newline="")
            writer = csv.DictWriter(output, fieldnames=["place_id", "year", "month", "northdeg", "city_id", "lat", "lon", "panoid"])
            writer.writeheader()
            for place in range(10):
                for view in range(4):
                    pano = f"pano_{place}_{view}"
                    writer.writerow(dict(place_id=place, year=2015+view, month=1, northdeg=12, city_id=city, lat="51.1", lon="-0.12345678901234567", panoid=pano))
                    # Filename latitude differs in formatting; matching must use identity, not pandas/string float output.
                    filename = f"gsv_cities/Images/{city}/{city}_{place:07d}_{2015+view}_01_012_51.100000_-0.12345678901234567_{pano}.jpg"
                    archive.writestr(filename, f"test-payload-{city}-{place}-{view}".encode())
            archive.writestr(f"gsv_cities/Dataframes/{city}.csv", output.getvalue())


def test_real_capture_identity_and_all_views_are_preserved(tmp_path):
    archive = tmp_path / "dataset.zip"
    make_archive(archive)
    with zipfile.ZipFile(archive) as source:
        eligible, _, _ = read_places(source)
    assert len(eligible) == 3
    assert sum(map(len, eligible.values())) == 30
    assert all(len(p["captures"]) == 4 for rows in eligible.values() for p in rows)


def test_prepared_train_dev_are_disjoint_balanced_and_reproducible(tmp_path):
    archive = tmp_path / "dataset.zip"
    make_archive(archive)
    first = prepare(archive, tmp_path / "out", train_places=12, dev_places=6, seed=5)
    second = prepare(archive, tmp_path / "out", train_places=12, dev_places=6, seed=5)
    train, dev = first
    assert train["manifest_fingerprint"] == second[0]["manifest_fingerprint"]
    assert dev["manifest_fingerprint"] == second[1]["manifest_fingerprint"]
    assert {p["place_key"] for p in train["places"]}.isdisjoint(p["place_key"] for p in dev["places"])
    assert train["cities"] == {"Boston": 4, "London": 4, "Paris": 4}
    assert train["image_count"] == 48
    assert dev["image_count"] == 24
    assert all(Path(image).is_file() for split in first for p in split["places"] for image in p["images"])


@pytest.mark.parametrize("name", ["../bad.jpg", "/absolute.jpg", "C:/bad.jpg", "a/../bad.jpg", "a\\bad.jpg"])
def test_archive_traversal_rejected(name):
    with pytest.raises(ValueError):
        safe_member(name)


def test_destination_rejects_existing_symlink_escape(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    root = tmp_path / "inside"
    root.mkdir()
    try:
        (root / "Images").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Creating symlinks is not permitted on this Windows host")
    with pytest.raises(ValueError):
        destination(root, "Images/escape.jpg")


def test_short_or_empty_selection_fails():
    for count in [0, 2]:
        with pytest.raises(ValueError):
            balanced_take({"London": [{"place_key": "London:0"}]}, count, 42)


def test_corrupt_extracted_file_is_restored(tmp_path):
    archive = tmp_path / "dataset.zip"
    make_archive(archive)
    train, _ = prepare(archive, tmp_path / "out", train_places=3, dev_places=3, seed=2)
    image = Path(train["places"][0]["images"][0])
    original = image.read_bytes()
    image.write_bytes(b"x" * len(original))
    prepare(archive, tmp_path / "out", train_places=3, dev_places=3, seed=2)
    assert image.read_bytes() == original
