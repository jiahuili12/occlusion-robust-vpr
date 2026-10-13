import io
from pathlib import Path
import sys
import zipfile
import zlib

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from remote_prepare_gsv import choose_ranges, decode_member, write_raw


def sample_zip():
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("Images/London/a.jpg", b"unique-image-a" * 100)
        archive.writestr("Images/London/b.jpg", b"unique-image-b" * 100)
    raw = stream.getvalue()
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        infos = archive.infolist()
        ends = {infos[0].header_offset: infos[1].header_offset, infos[1].header_offset: archive.start_dir}
    return raw, infos, ends


def test_local_headers_decode_same_as_zipfile():
    raw, infos, ends = sample_zip()
    begin, end, members = choose_ranges(infos, ends)[0]
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        for info in members:
            assert decode_member(raw[begin:end], begin, info) == archive.read(info)


def test_crc_and_truncation_detected():
    raw, infos, ends = sample_zip()
    info = infos[0]
    info.CRC ^= 1
    with pytest.raises(ValueError, match="CRC"):
        decode_member(raw[:ends[0]], 0, info)
    with pytest.raises(ValueError, match="Truncated"):
        decode_member(raw[:35], 0, info)


def test_widely_separated_images_use_separate_ranges():
    _, infos, _ = sample_zip()
    first, second = infos
    second.header_offset = 10000000
    ends = {first.header_offset: 100, second.header_offset: 10000100}
    ranges = choose_ranges(infos, ends)
    assert len(ranges) == 2
    assert sum(end-begin for begin,end,_ in ranges) == 200


def test_atomic_remote_write_rejects_traversal(tmp_path):
    with pytest.raises(ValueError):
        write_raw(tmp_path, "../escape.jpg", b"data")
    write_raw(tmp_path, "Images/London/a.jpg", b"valid")
    assert (tmp_path / "Images/London/a.jpg").read_bytes() == b"valid"
    assert not list(tmp_path.rglob("*.part"))
