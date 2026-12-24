"""Side files are written next to the structure file, never over it."""

from pathlib import Path
from unittest.mock import patch

import pytest

from synth_pdb.main import _side_file_path, main


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("a.pdb", "a.nef"),
        ("a.cif", "a.nef"),
        ("a.bcif", "a.nef"),
        ("a.PDB", "a.nef"),
        ("a", "a.nef"),
        ("run.1", "run.1.nef"),
        ("set.pdb.d/a.cif", "set.pdb.d/a.nef"),
    ],
)
def test_side_file_path(output: str, expected: str) -> None:
    assert _side_file_path(output, ".nef") == expected


@pytest.mark.parametrize("name", ["x.pdb", "x.cif", "x.bcif"])
@pytest.mark.parametrize(
    ("flag", "side_file"), [("--gen-nef", "x.nef"), ("--gen-couplings", "x_j.csv")]
)
def test_structure_file_survives(tmp_path: Path, name: str, flag: str, side_file: str) -> None:
    def generate(folder: Path, *extra: str) -> bytes:
        folder.mkdir()
        fmt = Path(name).suffix[1:]
        args = ["synth-pdb", "--length", "4", "--seed", "1", "--format", fmt]
        with patch("sys.argv", [*args, "--output", str(folder / name), *extra]):
            main()
        # The PDB header records the command line, so compare coordinates only.
        data = (folder / name).read_bytes()
        return b"".join(x for x in data.splitlines() if x[:4] == b"ATOM") if fmt == "pdb" else data

    plain = generate(tmp_path / "plain")
    with_side_file = generate(tmp_path / "side", flag)
    assert with_side_file == plain
    assert (tmp_path / "side" / side_file).exists()
