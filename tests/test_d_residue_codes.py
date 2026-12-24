"""D-residues carry the residue names the PDB's Chemical Component Dictionary uses."""

import io
import re
from pathlib import Path

import biotite.structure.info as struc_info
import biotite.structure.io.pdb as pdb
import pytest

from synth_pdb.batch_generator import BatchedGenerator
from synth_pdb.coupling import predict_couplings_from_structure
from synth_pdb.data import L_TO_D_MAPPING
from synth_pdb.generator import generate_pdb_content
from synth_pdb.validator import PDBValidator

# Codes written by synth-pdb 2.6.0 and earlier, and the correct ones.
OLD_CODES = {"DAN": "DSG", "DME": "MED", "DPH": "DPN", "DSE": "DSN"}


def _heavy_atoms(code: str) -> set[str]:
    template = struc_info.residue(code)
    return set(template.atom_name[template.element != "H"])


@pytest.mark.parametrize(("l_code", "d_code"), L_TO_D_MAPPING.items())
def test_code_is_the_d_form_in_the_ccd(l_code: str, d_code: str) -> None:
    assert struc_info.full_name(d_code).startswith("D-")
    assert _heavy_atoms(d_code) == _heavy_atoms(l_code)


@pytest.mark.parametrize("l_code", L_TO_D_MAPPING)
def test_no_close_contacts_between_bonded_atoms(l_code: str) -> None:
    content = generate_pdb_content(sequence_str=f"ALA-D-{l_code}-ALA", seed=1)
    validator = PDBValidator(content)
    validator.validate_all()
    bonded = []
    for note in validator.get_warnings():
        found = re.search(r"Atoms \S+-(\d+)-A and \S+-(\d+)-A are ([\d.]+)A apart", note)
        # The longest bond in a residue is C-S, 1.81 A.
        if found and found[1] == found[2] == "2" and float(found[3]) < 1.9:
            bonded.append(note)
    assert not bonded


def _d_peptide() -> str:
    return generate_pdb_content(sequence_str="ALA-D-ASN-D-MET-D-PHE-D-SER-ALA", seed=1)


def _with_old_codes(content: str) -> str:
    for old, new in OLD_CODES.items():
        assert f" {new} A" in content
        content = content.replace(f" {new} A", f" {old} A")
    return content


def test_files_with_the_old_codes_are_still_read() -> None:
    new, old = _d_peptide(), _with_old_codes(_d_peptide())

    def couplings(content: str) -> dict:
        structure = pdb.PDBFile.read(io.StringIO(content)).get_structure(model=1)
        return predict_couplings_from_structure(structure)

    def d_count(content: str) -> int:
        validator = PDBValidator(content)
        validator.validate_chirality()
        return sum("is a D-amino acid" in v for v in validator.get_violations())

    assert couplings(old) == couplings(new)
    assert d_count(old) == d_count(new) == 4


def test_minimizing_an_old_file_writes_the_new_codes(tmp_path: Path) -> None:
    from synth_pdb.physics import EnergyMinimizer

    source = tmp_path / "old.pdb"
    source.write_text(_with_old_codes(_d_peptide()))
    _, _, _, metadata = EnergyMinimizer()._preprocess_pdb_for_simulation(str(source), False, None)
    names = [entry["name"] for entry in metadata.values()]
    assert names == ["ALA", "DSG", "MED", "DPN", "DSN", "ALA"]


@pytest.mark.parametrize(("old", "new"), OLD_CODES.items())
def test_old_code_in_a_sequence_is_written_as_the_new_one(old: str, new: str) -> None:
    for sequence in (f"ALA-{old}-ALA", ["ALA", old, "ALA"]):
        content = generate_pdb_content(sequence_str=sequence, seed=1)  # type: ignore[arg-type]
        assert f" {new} A" in content and f" {old} A" not in content
    assert BatchedGenerator(f"ALA-{old}-ALA").sequence == ["ALA", new, "ALA"]
