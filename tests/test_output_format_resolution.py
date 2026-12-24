import pytest

from synth_pdb.main import resolve_output_format


@pytest.mark.parametrize(
    ("fmt", "output", "expected"),
    [
        (None, "peptide.cif", "cif"),
        (None, "peptide.bcif", "bcif"),
        (None, "peptide.PDB", "pdb"),
        (None, "peptide.txt", "pdb"),
        (None, None, "pdb"),
        ("cif", "peptide.cif", "cif"),
        ("cif", None, "cif"),
        ("pdb", "peptide.txt", "pdb"),
    ],
)
def test_resolve_output_format(fmt, output, expected):
    assert resolve_output_format(fmt, output) == expected


@pytest.mark.parametrize(
    ("fmt", "output"), [("pdb", "x.cif"), ("cif", "x.bcif"), ("bcif", "x.pdb")]
)
def test_explicit_format_contradicting_extension_is_an_error(fmt, output):
    with pytest.raises(ValueError, match="contradicts"):
        resolve_output_format(fmt, output)
