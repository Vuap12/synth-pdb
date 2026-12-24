"""The top-level package must import without its heavy dependencies.

``import synth_pdb`` used to import the generator, validator, physics
and MSA modules eagerly, dragging biotite, numpy, synth-nmr and OpenMM
into every process that touched the package -- including ones that only
wanted ``synth_pdb.data`` or ``synth_pdb.pdb_utils``. The public names
are now resolved lazily via PEP 562 ``__getattr__``.

These checks run in a subprocess because the test process itself has
already imported everything.
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run(code: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env=env,
        timeout=120,
    )


def test_importing_the_package_pulls_in_no_heavy_dependencies() -> None:
    result = _run("""
        import sys
        import synth_pdb

        heavy = [m for m in ("biotite", "numpy", "scipy", "synth_nmr", "openmm")
                 if m in sys.modules]
        assert not heavy, f"import synth_pdb pulled in {heavy}"
        # setuptools_scm generates _version.py on install; it only holds strings.
        loaded = [m for m in sys.modules
                  if m.startswith("synth_pdb.") and m != "synth_pdb._version"]
        assert not loaded, f"import synth_pdb loaded submodules {loaded}"
        assert isinstance(synth_pdb.__version__, str)
        """)
    assert result.returncode == 0, result.stderr


def test_lightweight_submodules_stay_lightweight() -> None:
    result = _run("""
        import sys
        from synth_pdb import data, pdb_utils

        assert "SER" in data.L_TO_D_MAPPING
        assert pdb_utils.get_current_date_pdb_format()
        heavy = [m for m in ("biotite", "synth_nmr", "openmm") if m in sys.modules]
        assert not heavy, f"lightweight submodules pulled in {heavy}"
        """)
    assert result.returncode == 0, result.stderr


def test_public_names_resolve_lazily_and_keep_identity() -> None:
    result = _run("""
        import sys
        import synth_pdb

        assert "biotite" not in sys.modules
        from synth_pdb import (
            BatchedGenerator,
            CoevolutionModel,
            EnergyMinimizer,
            MetropolisHastingsSampler,
            PDBValidator,
            PeptideGenerator,
            PeptideResult,
            generate_msa,
        )
        from synth_pdb.generator import PeptideGenerator as DirectPeptideGenerator

        # The lazy name is the very same object as the submodule's, and it
        # is cached on the package after first access.
        assert PeptideGenerator is DirectPeptideGenerator
        assert synth_pdb.PeptideGenerator is DirectPeptideGenerator
        for name in synth_pdb.__all__:
            assert name in dir(synth_pdb), name
            assert hasattr(synth_pdb, name), name
        """)
    assert result.returncode == 0, result.stderr


def test_submodules_are_still_reachable_as_attributes() -> None:
    """``import synth_pdb; synth_pdb.generator`` worked with eager imports."""
    result = _run("""
        import sys
        import synth_pdb

        assert callable(synth_pdb.generator.generate_pdb_content)
        for name in synth_pdb._LAZY_SUBMODULES:
            assert getattr(synth_pdb, name) is sys.modules[f"synth_pdb.{name}"], name
            assert name in dir(synth_pdb), name
        """)
    assert result.returncode == 0, result.stderr


def test_unknown_attribute_still_raises_attribute_error() -> None:
    result = _run("""
        import synth_pdb

        try:
            synth_pdb.NoSuchThing
        except AttributeError as exc:
            assert "NoSuchThing" in str(exc)
        else:
            raise AssertionError("expected AttributeError")
        assert not hasattr(synth_pdb, "NoSuchThing")
        """)
    assert result.returncode == 0, result.stderr
