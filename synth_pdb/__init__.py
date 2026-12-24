"""synth-pdb: reproducible synthetic protein structures.

The public names below are loaded lazily (PEP 562): importing
``synth_pdb`` itself pulls in none of the heavy dependencies (biotite,
numpy, synth-nmr, OpenMM) that the generator, validator and physics
modules need. Each name is imported from its submodule on first access
and then cached, so ``from synth_pdb import PeptideGenerator`` behaves
exactly as it did with eager imports -- it just pays for the import
only when the name is actually used. Lightweight submodules such as
``synth_pdb.data`` and ``synth_pdb.pdb_utils`` can therefore be used
without dragging the whole stack in.
"""

import logging
from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    # Re-exported for type checkers and IDEs; at runtime __getattr__
    # below resolves these names lazily instead.
    from synth_pdb.batch_generator import BatchedGenerator
    from synth_pdb.generator import PeptideGenerator, PeptideResult
    from synth_pdb.msa import CoevolutionModel, MetropolisHastingsSampler, generate_msa
    from synth_pdb.physics import EnergyMinimizer
    from synth_pdb.validator import PDBValidator

__all__ = [
    "BatchedGenerator",
    "CoevolutionModel",
    "EnergyMinimizer",
    "MetropolisHastingsSampler",
    "PDBValidator",
    "PeptideGenerator",
    "PeptideResult",
    "__version__",
    "generate_msa",
]

# Public name -> submodule that defines it.
_LAZY_ATTRIBUTES: dict[str, str] = {
    "BatchedGenerator": "synth_pdb.batch_generator",
    "CoevolutionModel": "synth_pdb.msa",
    "EnergyMinimizer": "synth_pdb.physics",
    "MetropolisHastingsSampler": "synth_pdb.msa",
    "PDBValidator": "synth_pdb.validator",
    "PeptideGenerator": "synth_pdb.generator",
    "PeptideResult": "synth_pdb.generator",
    "generate_msa": "synth_pdb.msa",
}

# Submodules that eager imports used to load as a side effect. They stay reachable
# as attributes, so ``import synth_pdb; synth_pdb.generator`` keeps working.
_LAZY_SUBMODULES = frozenset(
    {
        "batch_generator",
        "biophysics",
        "clash_repair",
        "data",
        "generator",
        "geometry",
        "msa",
        "packing",
        "pdb_utils",
        "physics",
        "relaxation",
        "scoring",
        "validator",
    }
)

# Get the root logger for this package
logger = logging.getLogger(__name__)

logger.debug("synth_pdb package initialized.")

try:
    from ._version import version as __version__  # type: ignore[import-not-found]
except ImportError:
    __version__ = "unknown"


def __getattr__(name: str) -> Any:
    """Resolve a public name or submodule on first access (PEP 562)."""
    if name in _LAZY_SUBMODULES:
        # Importing a submodule also binds it on the package.
        return import_module(f"{__name__}.{name}")
    module_name = _LAZY_ATTRIBUTES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    # Cache it so later accesses skip __getattr__ and identity is stable.
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """List the public names alongside whatever is already loaded."""
    return sorted(set(globals()) | set(__all__) | _LAZY_SUBMODULES)
