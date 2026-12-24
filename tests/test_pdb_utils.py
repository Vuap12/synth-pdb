import logging
from datetime import datetime

import pytest

from synth_pdb.pdb_utils import (
    assemble_pdb_content,
    create_pdb_header,
    extract_header_records,
    get_current_date_pdb_format,
)


def test_extract_header_records_ssbond():
    """Verify EXTRACTING SSBOND records from full PDB works."""
    pdb_content = (
        "HEADER    PEPTIDE\n"
        "SSBOND   1 CYS A    1    CYS A    6\n"
        "SSBOND   2 CYS A   10    CYS A   15\n"
        "ATOM      1  N   ALA A   1\n"
    )

    extracted = extract_header_records(pdb_content, "SSBOND")
    assert "SSBOND   1 CYS A    1    CYS A    6" in extracted
    assert "SSBOND   2 CYS A   10    CYS A   15" in extracted
    assert "ATOM" not in extracted


def test_extract_header_records_no_match():
    """Verify behavior when no records match."""
    pdb_content = "ATOM      1  N   ALA A   1\n"
    extracted = extract_header_records(pdb_content, "SSBOND")
    assert extracted == ""


def test_assemble_pdb_content_preservation():
    """Verify assemble_pdb_content respects extra_records."""
    atomic_content = (
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N"
    )
    extra = "SSBOND   1 CYS A    1    CYS A    6"

    full_pdb = assemble_pdb_content(atomic_content, 1, extra_records=extra)

    assert "HEADER" in full_pdb
    assert "SSBOND   1 CYS A    1    CYS A    6" in full_pdb
    assert "ATOM" in full_pdb


def test_source_date_epoch_sets_header_date(monkeypatch: pytest.MonkeyPatch) -> None:
    """SOURCE_DATE_EPOCH pins the HEADER date (UTC), whatever today is."""
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "0")
    assert get_current_date_pdb_format() == "01-JAN-70"

    # 2023-11-14T22:13:20Z; in UTC+14 it is already the 15th, so this also
    # pins the conversion to UTC rather than local time.
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1700000000")
    assert get_current_date_pdb_format() == "14-NOV-23"
    assert "14-NOV-23" in create_pdb_header(3).splitlines()[0]


def test_source_date_epoch_makes_seeded_output_byte_identical(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the date pinned, a seeded run reproduces the exact same file."""
    from synth_pdb.generator import generate_pdb_content

    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1700000000")
    first = generate_pdb_content(sequence_str="ACDEFG", seed=7)
    second = generate_pdb_content(sequence_str="ACDEFG", seed=7)
    assert first == second
    assert "14-NOV-23" in first.splitlines()[0]


def test_invalid_source_date_epoch_falls_back_to_today(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A malformed SOURCE_DATE_EPOCH warns and uses today's date."""
    for invalid in ("not-a-number", "-1", "1700000000.5", "99999999999999999999"):
        monkeypatch.setenv("SOURCE_DATE_EPOCH", invalid)
        with caplog.at_level(logging.WARNING, logger="synth_pdb.pdb_utils"):
            result = get_current_date_pdb_format()
        today = datetime.now()
        expected = f"{today.day:02d}-" + today.strftime("%b").upper() + f"-{today.year % 100:02d}"
        assert result == expected, invalid
        assert "SOURCE_DATE_EPOCH" in caplog.text
        caplog.clear()

    # An empty value is treated as unset, without a warning.
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "")
    with caplog.at_level(logging.WARNING, logger="synth_pdb.pdb_utils"):
        get_current_date_pdb_format()
    assert caplog.text == ""
