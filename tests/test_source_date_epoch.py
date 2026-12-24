"""SOURCE_DATE_EPOCH fixes the date in the PDB HEADER record."""

import logging
from datetime import datetime

import pytest

from synth_pdb import pdb_utils
from synth_pdb.pdb_utils import create_pdb_header, get_current_date_pdb_format


class _FixedNow(datetime):
    @classmethod
    def now(cls, tz=None):  # type: ignore[no-untyped-def,override]
        return cls(2026, 1, 21, 12, tzinfo=tz)


@pytest.fixture(autouse=True)
def _fixed_today(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pdb_utils, "datetime", _FixedNow)
    monkeypatch.delenv("SOURCE_DATE_EPOCH", raising=False)


@pytest.mark.parametrize(
    ("epoch", "expected"),
    [
        ("0", "01-JAN-70"),
        # One second either side of midnight UTC, so a local-time conversion fails
        # in every other time zone.
        ("1709251199", "29-FEB-24"),
        ("1709251200", "01-MAR-24"),
    ],
)
def test_header_date_comes_from_source_date_epoch(
    monkeypatch: pytest.MonkeyPatch, epoch: str, expected: str
) -> None:
    monkeypatch.setenv("SOURCE_DATE_EPOCH", epoch)
    assert get_current_date_pdb_format() == expected
    assert create_pdb_header(3).splitlines()[0].split()[-1] == expected


def test_without_the_variable_the_date_is_today() -> None:
    assert get_current_date_pdb_format() == "21-JAN-26"


@pytest.mark.parametrize("value", ["", "yesterday", "1.5", "-1", "9" * 30])
def test_invalid_value_falls_back_to_today_with_a_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, value: str
) -> None:
    monkeypatch.setenv("SOURCE_DATE_EPOCH", value)
    with caplog.at_level(logging.WARNING):
        assert get_current_date_pdb_format() == "21-JAN-26"
    assert "SOURCE_DATE_EPOCH" in caplog.text
