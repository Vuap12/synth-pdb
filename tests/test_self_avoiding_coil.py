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
        r - 1: {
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
    # random stream, and therefore the structure, exactly as it was.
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
    text = _coil(2, "AAAAAAAAAA")
    assert calls.count(5) == 2
    # The rebuild starts again at residue 1 (index 1 is the first look-ahead call).
    assert calls.index(1, 1) > calls.index(5)
    assert text.count(" CA ") == 10


def test_look_ahead_places_the_carbonyl_oxygen_from_psi() -> None:
    # O lies in the peptide plane opposite the next N, at psi + 180. Put one earlier
    # atom just beyond that point, where only an O placed there comes too close.
    prev_c = np.array([-0.5, 2.2, 0.0])
    n = np.array([0.0, 1.0, 0.0])
    ca = np.array([1.0, 1.0, 0.0])
    phi, psi = -60.0, -47.0
    c = generator._place_atom_with_dihedral(
        prev_c, n, ca, generator.BOND_LENGTH_CA_C, generator.ANGLE_N_CA_C, phi
    )
    o = generator._place_atom_with_dihedral(
        n, ca, c, generator.BOND_LENGTH_C_O, generator.ANGLE_CA_C_O, psi + 180.0
    )
    outward = (o - c) / np.linalg.norm(o - c)

    def is_clear(gap: float) -> bool:
        far = {name: np.full(3, 50.0) for name in ("N", "CA", "C", "O")}
        _, clear = generator._avoid_backbone_crossing(
            prev_c,
            n,
            ca,
            (phi, psi),
            {0: {**far, "C": o + gap * outward}, 1: far},
            2,
            lambda: (phi, psi),
            [False] * 4,
            lambda *_: False,
        )
        return clear

    assert not is_clear(generator.CROSSING_MIN_HEAVY - 0.1)
    assert is_clear(generator.CROSSING_MIN_HEAVY + 0.1)


@pytest.mark.parametrize("psi", [-47.0, 0.0, 120.0])
def test_predicted_oxygen_is_opposite_the_next_nitrogen(psi: float) -> None:
    n, ca = np.array([0.0, 1.0, 0.0]), np.array([1.0, 1.0, 0.0])
    c, o, next_n, _ = generator._predict_backbone_atoms(
        np.array([-0.5, 2.2, 0.0]), n, ca, -60.0, psi
    )
    assert np.degrees(struc.dihedral(n, ca, c, next_n)) == pytest.approx(psi, abs=1e-3)
    o_dihedral = np.degrees(struc.dihedral(n, ca, c, o))
    assert (o_dihedral - psi) % 360 == pytest.approx(180.0, abs=1e-3)
