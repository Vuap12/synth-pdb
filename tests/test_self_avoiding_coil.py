"""Random coils must not run back through themselves.

Each residue of a random coil draws its (phi, psi) independently, so on master a
30-residue coil failed synth-pdb's own validator for 48 of 60 seeds, mostly with
backbone atoms of distant residues on top of each other. The generator now
redraws angles that would land on the chain (``_avoid_backbone_crossing``) and
rebuilds a chain that boxes itself in.
"""

import io

import biotite.structure as struc
import biotite.structure.io.pdb as pdb
import numpy as np
import pytest

import synth_pdb.generator as generator
from synth_pdb.validator import PDBValidator

SEQUENCE = "ACDEFGHIKLMNPQRSTVWY"


def _atoms(text: str) -> struc.AtomArray:
    return pdb.PDBFile.read(io.StringIO(text)).get_structure(model=1)


def _closest_distant_ca(atoms: struc.AtomArray) -> float:
    """Closest CA-CA distance between residues at least four apart."""
    ca = atoms[atoms.atom_name == "CA"]
    d = np.linalg.norm(ca.coord[:, None] - ca.coord[None], axis=2)
    sep = np.abs(ca.res_id[:, None] - ca.res_id[None])
    return float(d[sep >= 4].min())


def _coil(seed: int, sequence: str = SEQUENCE) -> str:
    return generator.generate_pdb_content(
        sequence_str=sequence, conformation="random", seed=seed, metal_ions="none"
    )


def test_coil_backbone_never_crosses_itself() -> None:
    # On master, 7 of these 10 seeds put two distant CA atoms under 3.0 A apart.
    for seed in range(10):
        assert _closest_distant_ca(_atoms(_coil(seed))) >= 3.8, seed


@pytest.mark.slow
def test_most_coils_pass_the_validator() -> None:
    failing = []
    for seed in range(20):
        v = PDBValidator(pdb_content=_coil(seed, SEQUENCE + SEQUENCE[:10]))
        v.validate_all()
        failing += [seed] if v.get_violations() else []
    # Master failed 15 of these 20 seeds; remaining failures are side chains with
    # no clash-free rotamer.
    assert len(failing) <= 5, failing


def test_regular_helix_passes_the_look_ahead_unchanged() -> None:
    # Residues three apart in an alpha helix are only 5.0-5.4 A apart; the check
    # must not reject an ordinary helical turn.
    atoms = _atoms(generator.generate_pdb_content(sequence_str="A" * 14, seed=1))
    phi, psi, _ = struc.dihedral_backbone(atoms)
    phi, psi = np.degrees(phi), np.degrees(psi)
    coords = {
        r
        - 1: {
            n: atoms[(atoms.res_id == r) & (atoms.atom_name == n)][0].coord
            for n in ("N", "CA", "C", "O")
        }
        for r in range(1, 15)
    }

    def no_redraw() -> tuple[float, float]:
        raise AssertionError("a regular helix should not need a redraw")

    for i in range(2, 13):
        angles, clear = generator._avoid_backbone_crossing(
            coords[i - 1]["C"],
            coords[i]["N"],
            coords[i]["CA"],
            (phi[i], psi[i]),
            coords,
            i,
            no_redraw,
            [True] * 14,
            lambda *_: False,
        )
        assert clear and angles == (phi[i], psi[i])


def test_redraws_skip_ramachandran_outliers() -> None:
    # Start somewhere hopeless so every candidate is redrawn; an outlier must
    # never be returned in place of the original.
    coords = {j: {n: np.zeros(3) + 50.0 for n in ("N", "CA", "C", "O")} for j in range(3)}
    coords[0]["CA"] = np.array([0.0, 0.0, 0.0])
    draws = iter([(-20.0, -40.0)] * 60)
    angles, _ = generator._avoid_backbone_crossing(
        np.array([-1.0, 1.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([1.0, 1.0, 0.0]),
        (-60.0, -45.0),
        coords,
        3,
        lambda: next(draws),
        [True] * 5,
        lambda phi, psi: generator._is_ramachandran_outlier("ALA", None, False, phi, psi),
    )
    assert angles == (-60.0, -45.0)


def test_outlier_helper_matches_the_validator_categories() -> None:
    assert not generator._is_ramachandran_outlier("ALA", None, False, -60.0, -45.0)
    assert generator._is_ramachandran_outlier("ALA", None, False, -20.0, -40.0)
    assert not generator._is_ramachandran_outlier("GLY", None, False, 80.0, 0.0)


def test_coils_are_reproducible() -> None:
    assert _coil(3) == _coil(3)


def test_other_conformations_draw_no_extra_random_numbers(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    original = generator._avoid_backbone_crossing

    def spy(*args, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(args[5])
        return original(*args, **kwargs)

    monkeypatch.setattr(generator, "_avoid_backbone_crossing", spy)
    for conformation in ("alpha", "beta", "ppii"):
        generator.generate_pdb_content(sequence_str=SEQUENCE, conformation=conformation, seed=1)
    assert calls == []
    generator.generate_pdb_content(
        sequence_str="AAAAAAAAAA", structure="1-5:alpha,6-10:random", seed=1
    )
    assert calls and min(calls) >= 5


def test_coil_that_never_crosses_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    # Seed 3 of this short coil needs no redraw, so the look-ahead must leave the
    # random stream, and therefore the structure, exactly as it was. (Seed 2
    # needed no redraw only while the look-ahead predicted the carbonyl
    # oxygen at a fixed 180 degree dihedral instead of psi + 180.)
    with_check = _coil(3, "AAAAAAAA")
    monkeypatch.setattr(
        generator, "_avoid_backbone_crossing", lambda *args, **kwargs: (args[3], True)
    )
    assert _coil(3, "AAAAAAAA") == with_check


def test_trapped_chain_is_rebuilt(monkeypatch: pytest.MonkeyPatch) -> None:
    # Report the walk as trapped at residue 5 on the first build only: the chain
    # must be rebuilt from the start and the second build kept.
    original = generator._avoid_backbone_crossing
    calls: list[int] = []

    def trapped_once(*args, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(args[5])
        angles, clear = original(*args, **kwargs)
        return angles, clear and not (args[5] == 5 and calls.count(5) == 1)

    monkeypatch.setattr(generator, "_avoid_backbone_crossing", trapped_once)
    # Seed 2 reaches residue 5 without trapping on its own; seed 1 now
    # traps naturally at residue 4 with the corrected oxygen prediction.
    text = _coil(2, "AAAAAAAAAA")
    assert calls.count(5) == 2
    # The rebuild starts again at residue 1 (index 1 is the first look-ahead call).
    assert calls.index(1, 1) > calls.index(5)
    assert text.count(" CA ") == 10


def test_look_ahead_places_carbonyl_oxygen_opposite_the_next_nitrogen() -> None:
    # The carbonyl O(i) ends up in the peptide plane, opposite N(i+1):
    # its N-CA-C-O dihedral is psi + 180, not a fixed 180. The look-ahead
    # used the fixed value, so it checked clearance for an oxygen ~0.85 A
    # away from where the oxygen is actually written.
    from synth_pdb.data import (
        ANGLE_CA_C_O,
        ANGLE_N_CA_C,
        BOND_LENGTH_CA_C,
        BOND_LENGTH_C_O,
    )

    atoms = _atoms(generator.generate_pdb_content(sequence_str="A" * 8, seed=1))
    phi, psi, _ = struc.dihedral_backbone(atoms)
    index = 4
    phi_i, psi_i = float(np.degrees(phi[index])), float(np.degrees(psi[index]))

    def coord(res_id: int, name: str) -> np.ndarray:
        return atoms[(atoms.res_id == res_id) & (atoms.atom_name == name)][0].coord

    prev_c, n, ca = coord(index, "C"), coord(index + 1, "N"), coord(index + 1, "CA")
    c = generator._place_atom_with_dihedral(prev_c, n, ca, BOND_LENGTH_CA_C, ANGLE_N_CA_C, phi_i)
    oxygen = generator._place_atom_with_dihedral(
        n, ca, c, BOND_LENGTH_C_O, ANGLE_CA_C_O, psi_i + 180.0
    )
    oxygen_fixed_180 = generator._place_atom_with_dihedral(
        n, ca, c, BOND_LENGTH_C_O, ANGLE_CA_C_O, 180.0
    )
    # Sanity: psi + 180 is where the written oxygen is; fixed 180 is not.
    assert np.linalg.norm(oxygen - coord(index + 1, "O")) < 0.1
    assert np.linalg.norm(oxygen_fixed_180 - coord(index + 1, "O")) > 0.5

    # Put an earlier residue's N 2.2 A from the true oxygen position --
    # inside the 2.6 A N-O limit -- but clear of every atom the fixed-180
    # prediction would place, so only the correct prediction redraws.
    direction = (oxygen - c) / np.linalg.norm(oxygen - c) + (
        oxygen - oxygen_fixed_180
    ) / np.linalg.norm(oxygen - oxygen_fixed_180)
    probe = oxygen + 2.2 * direction / np.linalg.norm(direction)
    far = np.array([100.0, 100.0, 100.0])
    coords = {
        j: {
            name: far + np.array([10.0 * j, float(k), 0.0])
            for k, name in enumerate(("N", "CA", "C", "O"))
        }
        for j in range(index)
    }
    coords[0]["N"] = probe

    redraws: list[tuple[float, float]] = []

    def redraw() -> tuple[float, float]:
        redraws.append((-120.0, 130.0))
        return redraws[-1]

    angles, clear = generator._avoid_backbone_crossing(
        prev_c,
        n,
        ca,
        (phi_i, psi_i),
        coords,
        index,
        redraw,
        [True] * 8,
        lambda *_: False,
    )
    assert redraws, "the true oxygen position is inside the N-O limit"
    assert clear and angles == (-120.0, 130.0)
