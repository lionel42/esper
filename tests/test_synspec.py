"""Import of the runs of a Synspec GC 955 (esper.sources.synspec)."""

from __future__ import annotations

import struct
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from esper import db
from esper.sources import declared_instrument, synspec
from esper.upload import upload


def _bin_bytes(
    start: datetime,
    detector1,
    flags: int = 0,
    sample_code: int = 0,
    detector2=None,
) -> bytes:
    """A BIN file in the layout of the module (version 8.1)."""
    header = bytearray(synspec.HEADER_SIZE)
    magic = synspec.MAGIC + b"8.1\x1a"
    header[: len(magic)] = magic
    struct.pack_into("<H", header, 0x2B, synspec.RECORD.itemsize)
    struct.pack_into("<H4B", header, 0x7F, 2026, 10, 22, 14, 34)
    struct.pack_into(
        "<H4B",
        header,
        0xA6,
        *(start.year, start.month, start.day, start.hour, start.minute),
    )
    header[0xAC], header[0xAD] = flags, sample_code
    header[0xAE : 0xAE + 8] = b"act_run\0"
    program = b"C:\\GC955\\act_run.prg\0"
    header[0x222 : 0x222 + len(program)] = program
    header[0x346 : 0x346 + 12] = b"\x0bODON DEVICE"
    records = np.zeros(len(detector1), dtype=synspec.RECORD)
    records["detector1"] = detector1
    records["detector2"] = -22 if detector2 is None else detector2
    records["status1"] = records["status2"] = 8
    records["analog6"] = 2887
    return bytes(header) + records.tobytes()


def _write_run(root, start: datetime, detector1, **kwargs):
    folder = root / f"D_{start:%y%m}" / f"D_{start:%y%m%d}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"M_{start:%d%H%M}.BIN"
    path.write_bytes(_bin_bytes(start, detector1, **kwargs))
    return path


def test_read_bin(tmp_path):
    path = _write_run(tmp_path, datetime(2026, 10, 31, 23, 40), [2, -1, -5, 400])
    run = synspec.read_bin(path)
    header = run.header
    assert header.version == "8.1"
    assert header.start == datetime(2026, 10, 31, 23, 40)
    assert header.last_validation == datetime(2026, 10, 22, 14, 34)
    assert (header.method, header.program, header.device) == (
        "act_run",
        "C:\\GC955\\act_run.prg",
        "ODON DEVICE",
    )
    assert header.name == "261031.2340.air"
    assert not header.bad
    assert run.warnings == []
    assert run.data.index.name == "rt"
    np.testing.assert_allclose(run.data.index, [0, 0.2, 0.4, 0.6])
    assert run.data["detector1"].tolist() == [2, -1, -5, 400]
    assert run.data["detector2"].tolist() == [-22] * 4
    assert run.data["analog6"].tolist() == [2887] * 4


def test_header_flags():
    raw = _bin_bytes(datetime(2026, 10, 1), [0], flags=0x10, sample_code=8)
    header = synspec.parse_header(raw)
    assert header.bad
    assert header.sample_type == "tank"
    assert header.name == "261001.0000.tank"
    other = synspec.parse_header(_bin_bytes(datetime(2026, 10, 1), [0], sample_code=2))
    assert other.sample_type == "code2"


def test_header_kept_whole(tmp_path):
    path = _write_run(tmp_path, datetime(2026, 10, 1), [1])
    header = synspec.read_bin(path).header
    assert header.raw == path.read_bytes()[: synspec.HEADER_SIZE]


def test_unknown_version_warns(tmp_path):
    path = tmp_path / "M_010000.BIN"
    raw = _bin_bytes(datetime(2026, 10, 1), [1]).replace(b"8.1\x1a", b"9.0\x1a", 1)
    path.write_bytes(raw)
    run = synspec.read_bin(path)
    assert run.header.version == "9.0"
    assert run.warnings == ["M_010000.BIN: version 9.0 of the format, read as 8.1"]


def test_not_a_synspec_file():
    with pytest.raises(ValueError, match="not a SYNTECH"):
        synspec.parse_header(b"x" * synspec.HEADER_SIZE)


def test_points_being_written(tmp_path):
    path = tmp_path / "M_010000.BIN"
    path.write_bytes(_bin_bytes(datetime(2026, 10, 1), [1, 2])[:-3])
    with pytest.raises(ValueError, match="multiple of 30"):
        synspec.read_bin(path)


def test_name_not_the_start(tmp_path):
    path = tmp_path / "M_010020.BIN"
    path.write_bytes(_bin_bytes(datetime(2026, 10, 1), [1]))
    assert synspec.read_bin(path).warnings == [
        "M_010020.BIN: the header starts 2026-10-01 00:00"
    ]


def test_read_txt(tmp_path):
    path = tmp_path / "M_312340.TXT"
    path.write_text("0\t 2\t -22\n1\t -1\t -22\n2\t -5\t -21\n")
    table = synspec.read_txt(path)
    assert list(table.columns) == ["detector1", "detector2"]
    np.testing.assert_allclose(table.index, [0, 0.2, 0.4])
    assert table["detector1"].tolist() == [2, -1, -5]


def test_find_runs(tmp_path):
    first = _write_run(tmp_path, datetime(2026, 9, 30, 23, 40), [1])
    second = _write_run(tmp_path, datetime(2026, 10, 1, 0, 0), [1], sample_code=4)
    (first.parent / "M_302340.TXT").write_text("0\t 1\t -22\n")
    (tmp_path / "D_2610" / "notes.txt").write_text("")
    broken = second.parent / "M_010020.BIN"
    broken.write_bytes(b"not a run")

    runs = synspec.find_runs(tmp_path)
    assert [(r.name, r.file) for r in runs] == [
        ("260930.2340.air", first),
        ("261001.0000.zero", second),
        ("M_010020", None),  # incomplete: not imported
    ]
    assert synspec.find_bin_files(tmp_path / "D_2610") == [second, broken]
    assert synspec.find_bin_files(second.parent) == [second, broken]
    assert synspec.find_bin_files(first.parent / "M_302340.TXT") == [first]


def test_upload(tmp_path):
    root = tmp_path / "due"
    _write_run(root, datetime(2026, 10, 31, 23, 20), [1, 2, 3])
    _write_run(root, datetime(2026, 10, 31, 23, 40), [4, 5, 6, 7], flags=0x10)
    data_dir = tmp_path / "esper"

    summary = upload(root, data_dir, instrument="synspec")
    assert declared_instrument(data_dir) == "synspec"
    assert summary.imported == ["261031.2320.air", "261031.2340.air"]
    con = db.connect(data_dir)
    row = con.execute(
        "SELECT sample_type, acq_datetime, rt_start_s, rt_stop_s, n_peaks, acq_start,"
        " acq_start_source, instrument, peak_source, chromatogram_file FROM measurement"
        " WHERE name = ?",
        ("261031.2340.air",),
    ).fetchone()
    assert row == (
        "air",
        "2026-10-31T23:40:00",
        0.0,
        pytest.approx(0.6),
        0,
        "2026-10-31T23:40:00.000",
        "synspec",
        "synspec",
        None,
        "chromatograms/261031.2340.air.parquet",
    )
    frame = pd.read_parquet(data_dir / row[-1])
    assert list(frame.columns) == ["tic"]
    assert frame["tic"].tolist() == [4, 5, 6, 7]
    assert '"flags": 16' in frame.attrs[synspec.PROVENANCE]

    assert upload(root, data_dir).skipped_unchanged == summary.imported
