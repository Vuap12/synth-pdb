import numpy as np

from synth_pdb.generator import generate_pdb_content
from synth_pdb.validator import PDBValidator


def test_d_amino_acid_generation_basic():
    """Test that a sequence with D-amino acids can be parsed and generated.
    The sequence 'D-ALA-ALA' should result in a 2-residue peptide.
    """
    # This should fail if D- prefix is not recognized
    sequence = "D-ALA-ALA"
    pdb_content = generate_pdb_content(sequence_str=sequence, length=2)

    assert "DAL" in pdb_content
    # We expect D-ALA residues to still be labeled as 'ALA' in the PDB file
    # (as 'DALA' is not a standard PDB name, though some models use it).
    # However, the validator should know they are 'D'.

    PDBValidator(pdb_content)
    # At this point, the validator doesn't know it's a D-amino acid
    # because the PDB residue name is just 'ALA'.
    # PROPOSAL: We might want to mark them in the PDB or pass metadata.
    # Standard PDB usually uses DAL for D-Alanine, but many tools stay with ALA.
    # Let's see how our validator handles it.


def test_d_amino_acid_chirality_inversion():
    """Test that D-ALA has inverted chirality compared to L-ALA."""
    l_pdb = generate_pdb_content(sequence_str="ALA", length=1)
    d_pdb = generate_pdb_content(sequence_str="D-ALA", length=1)

    l_val = PDBValidator(l_pdb)
    d_val = PDBValidator(d_pdb)

    # We need to extract the improper dihedral N-CA-C-CB
    def get_improper(validator):
        atoms = validator.atoms
        n = [a for a in atoms if a["atom_name"] == "N"][0]
        ca = [a for a in atoms if a["atom_name"] == "CA"][0]
        c = [a for a in atoms if a["atom_name"] == "C"][0]
        cb = [a for a in atoms if a["atom_name"] == "CB"][0]
        return validator._calculate_dihedral_angle(
            n["coords"], ca["coords"], c["coords"], cb["coords"]
        )

    l_improper = get_improper(l_val)
    d_improper = get_improper(d_val)

    # D-amino acids should have the opposite sign of L-amino acids
    # L-ALA is ~ +34 (in our generator)
    # D-ALA should be ~ -34
    assert np.sign(l_improper) != np.sign(d_improper)
    assert abs(l_improper - (-d_improper)) < 5.0


def test_d_amino_acid_validation():
    """Test that the validator correctly identifies D-amino acids if specified."""
    # We need a way to tell the validator that a residue is D-chiral.
    # One way is to check the Remark or have a special residue name in the validator's internal state.
    # For now, let's assume if we specify "D-ALA" in the generator,
    # it stays "D-ALA" in the AtomArray for validation if we pass it directly.

    sequence = "D-ALA-ALA"
    pdb_content = generate_pdb_content(sequence_str=sequence, length=2)

    validator = PDBValidator(pdb_content)
    validator.validate_chirality()

    violations = validator.get_violations()
    chirality_violations = [v for v in violations if "Chirality violation" in v]

    # This should pass without violations if implemented correctly
    assert len(chirality_violations) == 0


def test_d_amino_acid_restoration_after_minimization(mocker):
    """Verify that DAL names are restored after OpenMM minimization (which reverts them to ALA)."""
    from synth_pdb.generator import generate_pdb_content

    # Mock OpenMM minimizer to simulate success and return a PDB where DAL has become ALA
    mock_minimizer = mocker.patch("synth_pdb.physics.EnergyMinimizer")
    mock_instance = mock_minimizer.return_value

    # Create a dummy PDB content where DAL is ALA (simulating OpenMM behavior)
    mock_pdb_content = (
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N\n"
        "ATOM      2  CA  ALA A   1       1.000   1.000   1.000  1.00  0.00           C\n"
        "TER\n"
    )

    # Mock add_hydrogens_and_minimize to write this content to the output path
    def mock_min(input_path, output_path, **kwargs):
        with open(output_path, "w") as f:
            f.write(mock_pdb_content)
        return True

    mock_instance.add_hydrogens_and_minimize.side_effect = mock_min

    # Run generation with minimization
    # We must ensure minimize_energy=True and a D-amino acid is used
    pdb_output = generate_pdb_content(sequence_str="D-ALA", length=1, minimize_energy=True)

    # DAL should be restored in the PDB string
    assert "DAL" in pdb_output
    assert "ALA" not in pdb_output


def test_d_amino_acids_use_chemical_component_dictionary_codes():
    """D-ASN/MET/PHE/SER are written DSG/MED/DPN/DSN, never the legacy codes."""
    pdb_content = generate_pdb_content(sequence_str="D-ASN-D-MET-D-PHE-D-SER", length=4, seed=1)
    for canonical in ("DSG", "MED", "DPN", "DSN"):
        assert f" {canonical} " in pdb_content
    for legacy in ("DAN", "DME", "DPH", "DSE"):
        assert f" {legacy} " not in pdb_content


def test_legacy_d_amino_acid_codes_are_still_read():
    """A file written by an older release (DSE for D-SER) validates as D."""
    pdb_content = generate_pdb_content(sequence_str="D-SER-ALA", length=2, seed=1)
    assert " DSN " in pdb_content
    legacy_content = pdb_content.replace(" DSN ", " DSE ")

    validator = PDBValidator(legacy_content)
    validator.validate_chirality()
    violations = validator.get_violations()
    # Recognised as a D-amino acid, so its mirrored chirality is expected
    # rather than reported as a chirality violation.
    assert any("DSE" in v and "D-amino acid" in v for v in violations)
    assert not any("Chirality violation" in v for v in violations)


def test_reader_parent_maps_cover_canonical_and_legacy_codes():
    """Chemical-shift and RDC parent lookups resolve old and new codes alike."""
    from synth_pdb.chemical_shifts import _PARENT_MAP as shift_parent_map
    from synth_pdb.rdc import _PARENT_MAP as rdc_parent_map

    expected = {
        "DSG": "ASN",
        "DAN": "ASN",
        "MED": "MET",
        "DME": "MET",
        "DPN": "PHE",
        "DPH": "PHE",
        "DSN": "SER",
        "DSE": "SER",
    }
    for code, parent in expected.items():
        assert shift_parent_map[code] == parent
        assert rdc_parent_map[code] == parent
