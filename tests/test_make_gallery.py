"""The gallery regeneration script: fixed seeds, documented sizes."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "make_gallery.py"


@pytest.fixture(scope="module")
def gallery():
    spec = importlib.util.spec_from_file_location("make_gallery", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_every_gallery_image_has_a_fixed_seed_and_a_size(gallery):
    names = [item.name for item in gallery.ITEMS]
    assert names == [
        "alpha_helix",
        "beta_sheet",
        "random_coil",
        "leucine_zipper",
        "zinc_finger",
        "collagen",
        "cryo_em",
        "saxs_profile",
    ]
    assert all(isinstance(item.seed, int) for item in gallery.ITEMS)
    sizes = {item.name: item.size for item in gallery.ITEMS}
    assert sizes["alpha_helix"] == (481, 504)
    assert sizes["cryo_em"] == (484, 500)
    assert sizes["saxs_profile"] == (2400, 1500)


def test_check_passes_on_the_committed_images(gallery):
    assert gallery.main(["--check"]) == 0


def test_png_size_reads_the_header(gallery, tmp_path):
    path = tmp_path / "x.png"
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + b"\x00\x00\x00\rIHDR"
        + (481).to_bytes(4, "big")
        + (504).to_bytes(4, "big")
    )
    assert gallery.png_size(path) == (481, 504)
    with pytest.raises(ValueError, match="not a PNG"):
        gallery.png_size(SCRIPT)


def test_parse_atoms_and_saxs_profile(gallery):
    from synth_pdb.generator import create_atom_line

    pdb = "\n".join(
        create_atom_line(
            i + 1,
            "CA",
            "ALA",
            "A",
            i + 1,
            3.8 * i,
            0.0,
            0.0,
            "C",
            alt_loc="",
            insertion_code="",
        )
        for i in range(10)
    )
    atoms = gallery.parse_atoms(pdb)
    assert len(atoms) == 10
    assert atoms[0].element == "C"
    q_values, intensity = gallery.saxs_profile(atoms)
    assert q_values[0] == pytest.approx(0.01)
    assert q_values[-1] == pytest.approx(0.4)
    # A rod's profile falls off with q.
    assert intensity[0] > intensity[-1] > 0
    assert np.all(np.isfinite(intensity))


def test_orient_puts_the_long_axis_first(gallery):
    rng = np.random.default_rng(0)
    coords = np.column_stack([rng.normal(0, 10, 50), rng.normal(0, 1, 50), rng.normal(0, 1, 50)])
    oriented = gallery.orient(coords)
    spans = oriented.max(axis=0) - oriented.min(axis=0)
    assert spans[0] >= spans[1]
