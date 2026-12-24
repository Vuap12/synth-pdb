# synth-pdb

[![PyPI version](https://img.shields.io/pypi/v/synth-pdb)](https://pypi.org/project/synth-pdb/)
[![Python versions](https://img.shields.io/pypi/pyversions/synth-pdb)](https://pypi.org/project/synth-pdb/)
[![Tests](https://github.com/elkins-lab/synth-pdb/actions/workflows/test.yml/badge.svg)](https://github.com/elkins-lab/synth-pdb/actions/workflows/test.yml)
[![codecov](https://codecov.io/gh/elkins-lab/synth-pdb/branch/master/graph/badge.svg)](https://codecov.io/gh/elkins-lab/synth-pdb)
[![Documentation](https://img.shields.io/badge/docs-live-brightgreen)](https://elkins-lab.github.io/synth-pdb/)
[![Web demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://synth-pdb.streamlit.app/)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.18357242-blue)](https://doi.org/10.5281/zenodo.18357242)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Generate reproducible synthetic protein structures, plus matching NMR, SAXS and cryo-EM
data, for testing software, teaching structural biology and building controlled ML
benchmarks.**

<table>
  <tr>
    <td align="center"><img src="https://raw.githubusercontent.com/elkins-lab/synth-pdb/master/docs/images/gallery/alpha_helix.png" width="230" alt="Generated alpha helix"><br><sub><code>--conformation alpha</code></sub></td>
    <td align="center"><img src="https://raw.githubusercontent.com/elkins-lab/synth-pdb/master/docs/images/gallery/beta_sheet.png" width="230" alt="Generated beta strand"><br><sub><code>--conformation beta</code></sub></td>
    <td align="center"><img src="https://raw.githubusercontent.com/elkins-lab/synth-pdb/master/docs/images/gallery/zinc_finger.png" width="230" alt="Generated zinc finger with coordinated Zn2+"><br><sub>zinc finger, Zn²⁺ placed automatically</sub></td>
  </tr>
</table>

## Why synth-pdb?

- **Known ground truth.** Every structure comes from parameters you chose. With `--seed`,
  the same command and version give the same file, and each PDB header records both.
  The header also has today's date; set `SOURCE_DATE_EPOCH` to fix it.
- **Fine-grained control.** Set the sequence, per-region secondary structure (helix, strand,
  PPII, β-turns), D-amino acids, head-to-tail cyclization, disulfides, metal sites and
  phosphorylation.
- **Matching observables.** Export NOE restraints (NEF), chemical shifts, J-couplings, RDCs,
  relaxation rates, CD spectra, SAXS profiles, cryo-EM maps, MSAs and distograms for the
  same structure.
- **Checked geometry.** A built-in MolProbity-style validator checks bonds, angles,
  Ramachandran regions, clashes, chirality and rotamers. Most default structures pass with
  zero violations, and `--guarantee-valid` retries until one does.
- **Built for pipelines.** A vectorized batch generator returns C-contiguous NumPy arrays
  ready for PyTorch, JAX or MLX. It builds 1,000 full-atom structures in under a second on
  a laptop.

> [!NOTE]
> synth-pdb builds **idealized synthetic structures**. It is not a structure-prediction
> method, and optional energy minimization does not make a model experimentally validated.
> See [Scope and limitations](https://elkins-lab.github.io/synth-pdb/science/scope-and-limitations/)
> before treating outputs as scientific ground truth.

## Install

```bash
python -m pip install synth-pdb        # Python 3.11+
synth-pdb --version
```

Add optional integrations only when you need them:

| Extra | Adds |
| --- | --- |
| `synth-pdb[physics]` | OpenMM energy minimization, MD equilibration, docking prep |
| `synth-pdb[saxs]` / `synth-pdb[cryo-em]` | SAXS profiles / MRC density maps |
| `synth-pdb[viz]` | Plotting and notebook 3D viewers |
| `synth-pdb[ai]` | Structure clustering (`--mode ai --ai-op cluster`) and retraining the quality filter |
| `synth-pdb[acceleration]` | Numba JIT for geometry kernels |
| `synth-pdb[full]` | Everything above, plus GNN, protein language model and local LLM support |

## Quick start

```bash
# A 20-residue alpha helix, reproducible with --seed
synth-pdb --length 20 --conformation alpha --seed 7 --output helix.pdb

# Mixed secondary structure: keep the best of 10 attempts by validation score
synth-pdb --sequence MKTAYIAKQRQISFVKSHFSRQ \
          --structure "1-10:alpha,11-14:typeII,15-22:beta" \
          --best-of-N 10 --seed 1 --output mixed.pdb

# A structure plus synthetic NMR data: NOE restraints, chemical shifts, relaxation (NEF)
synth-pdb --length 30 --seed 7 --gen-nef --gen-shifts --gen-relax --output nmr_test.pdb

# Open the result in an interactive 3D viewer in your browser
synth-pdb --length 20 --conformation beta --visualize
```

Every option is listed in the
[Command-Line Reference](https://elkins-lab.github.io/synth-pdb/guides/cli-reference/),
and the [CLI Cookbook](https://elkins-lab.github.io/synth-pdb/examples/cookbook/) has
dozens of ready-made recipes.

Prefer a browser? **[Try the web demo](https://synth-pdb.streamlit.app/)**: generate, validate and download
structures and their NMR data, with no install
([about the demo](https://elkins-lab.github.io/synth-pdb/getting-started/web-demo/)).

## Python API

```python
from synth_pdb import BatchedGenerator, PDBValidator, PeptideGenerator

# One structure, as a Biotite AtomArray and as PDB text
result = PeptideGenerator("LKELEKELEKELEKELEKEL", conformation="alpha", seed=7).generate()
atoms = result.structure          # biotite.structure.AtomArray
result.save("zipper.pdb")

validator = PDBValidator(result.pdb)
validator.validate_all()
print(validator.get_violations())  # [] for this helix

# 1,000 structures at once, as a (1000, n_atoms, 3) NumPy array
batch = BatchedGenerator("ACDEFGHIKLMNPQRSTVWY", n_batch=1000, full_atom=True).generate_batch(seed=0)
coords = batch.coords              # e.g. torch.from_numpy(coords) shares the same memory
```

See the [API reference](https://elkins-lab.github.io/synth-pdb/api/overview/) for every
module.

## Who uses it for what

| If you are… | synth-pdb gives you… | Start here |
| --- | --- | --- |
| **Writing or testing structural-biology software** | Small, deterministic PDB/mmCIF/NEF fixtures with known properties and deliberate defects, plus ready-made pytest fixtures | [Tutorial](https://elkins-lab.github.io/synth-pdb/tutorials/test-structure-code/), [testing guide](https://elkins-lab.github.io/synth-pdb/guides/testing/) |
| **Training or benchmarking ML models** | Bulk datasets, hard decoys, contact maps, distograms and zero-copy tensors | [Tutorial](https://elkins-lab.github.io/synth-pdb/tutorials/ml-benchmark/), [ML guide](https://elkins-lab.github.io/synth-pdb/guides/ml-researchers/) |
| **An NMR spectroscopist** | Synthetic NOEs, shifts, couplings, RDCs and relaxation for pipeline validation | [NMR guide](https://elkins-lab.github.io/synth-pdb/guides/nmr-spectroscopists/) |
| **Teaching structural biology** | A browser-only classroom exercise, and Colab notebooks where students build, break and measure structures | [Classroom exercise](https://elkins-lab.github.io/synth-pdb/tutorials/classroom-helix-vs-strand/), [tutorial catalog](https://elkins-lab.github.io/synth-pdb/tutorial-catalog/) |

## Interactive tutorials

More than 40 notebooks run in Google Colab with no local setup. Good places to start:

| Tutorial | Topic | |
| --- | --- | --- |
| Ramachandran Landscape Explorer | Backbone geometry, for beginners | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elkins-lab/synth-pdb/blob/master/examples/interactive_tutorials/ramachandran_explorer.ipynb) |
| Bulk Dataset Factory | ML training data | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elkins-lab/synth-pdb/blob/master/examples/ml_integration/dataset_factory.ipynb) |
| The Virtual NMR Spectrometer | Relaxation and chemical shifts | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elkins-lab/synth-pdb/blob/master/examples/interactive_tutorials/virtual_nmr_spectrometer.ipynb) |
| The Hard Decoy Challenge | Negative samples for robust models | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/elkins-lab/synth-pdb/blob/master/examples/ml_integration/hard_decoy_challenge.ipynb) |

The [full catalog](https://elkins-lab.github.io/synth-pdb/tutorial-catalog/) lists every
notebook with difficulty, run time and learning paths for ML engineers, biophysicists and
drug designers.

## Documentation

The **[documentation site](https://elkins-lab.github.io/synth-pdb/)** covers:

- [Getting started](https://elkins-lab.github.io/synth-pdb/getting-started/quickstart/) and [viewing an existing PDB file](https://elkins-lab.github.io/synth-pdb/getting-started/view-existing-pdb/)
- [Feature overview](https://elkins-lab.github.io/synth-pdb/features/) and [understanding the PDB output](https://elkins-lab.github.io/synth-pdb/guides/pdb-output/)
- [Scientific background](https://elkins-lab.github.io/synth-pdb/science/ground-truth-philosophy/), [Biophysics 101](https://elkins-lab.github.io/synth-pdb/science/biophysics-101/), [glossary](https://elkins-lab.github.io/synth-pdb/science/glossary/) and [references](https://elkins-lab.github.io/synth-pdb/science/references/)
- [Changelog](https://elkins-lab.github.io/synth-pdb/about/changelog/) and [roadmap](https://elkins-lab.github.io/synth-pdb/about/roadmap/)

## Contributing

Bug reports, questions and pull requests are welcome. Please open an
[issue](https://github.com/elkins-lab/synth-pdb/issues) or start a
[discussion](https://github.com/elkins-lab/synth-pdb/discussions) before large changes,
and see [CONTRIBUTING.md](https://github.com/elkins-lab/synth-pdb/blob/master/CONTRIBUTING.md)
for the development setup.

synth-pdb is part of a family of synthetic-biophysics tools, including
[synth-nmr](https://github.com/elkins-lab/synth-nmr) and
[synth-saxs](https://github.com/elkins-lab/synth-saxs). See
[related projects](https://elkins-lab.github.io/synth-pdb/science/references/#related-projects).

## Citation

If synth-pdb contributes to your work, please cite it
([CITATION.cff](https://github.com/elkins-lab/synth-pdb/blob/master/CITATION.cff)):

```bibtex
@software{synth_pdb,
  author    = {Elkins, George},
  title     = {synth-pdb: Reproducible Synthetic Protein Structures and Simulated Experimental Data},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.18357242},
  url       = {https://github.com/elkins-lab/synth-pdb}
}
```

## License

[MIT](https://github.com/elkins-lab/synth-pdb/blob/master/LICENSE)
