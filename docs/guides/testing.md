# Use synth-pdb in your test suite

If you write software that reads, transforms or analyses protein structures, your tests need structures. Real PDB entries are large, can change when the PDB remediates them, and rarely have exactly the property a test needs. synth-pdb builds small structures to order, and **the same arguments and seed always give the same coordinates**, so a test can say exactly what it needs and get the same input on every machine.

synth-pdb ships a pytest plugin. Once synth-pdb is installed in the environment where your tests run, the fixtures below are available in every test, with no import or `conftest.py` needed.

```bash
pip install synth-pdb
```

For a worked example that tests an analysis module against textbook geometry, see the tutorial [Test your structure code against known geometry](../tutorials/test-structure-code.md).

## Fixtures

| Fixture | What you get |
|---|---|
| `synth_pdb_structure` | A small structure (a 10-residue helix, `ACDEFGHIKL`, seed 0) as a `SyntheticStructure` |
| `synth_pdb_file` | That structure written to a temporary `.pdb` file (a `pathlib.Path`) |
| `synth_nef_file` | A NEF file of synthetic NOE distance restraints for that structure |
| `synth_pdb_factory` | A function to build any structure inside a test |

A `SyntheticStructure` has:

- `.pdb`: the PDB text
- `.atoms`: a [Biotite](https://www.biotite-python.org/) `AtomArray` (a new copy each time, so a test can modify it freely)
- `.sequence`, `.conformation`, `.seed` and `.options`: the arguments that built it
- `.write(path)`: writes the PDB text and returns the path

## Examples

Test a parser against a known structure:

```python
def test_reads_every_residue(synth_pdb_file):
    model = my_parser.read(synth_pdb_file)
    assert model.residue_count == 10
```

Ask for a different structure with the `synth_pdb` marker. It takes the same arguments as the factory:

```python
import pytest

@pytest.mark.synth_pdb(sequence="ACDEFGHIKLMNPQRSTVWY", conformation="beta", seed=3)
def test_strand_is_extended(synth_pdb_structure):
    atoms = synth_pdb_structure.atoms
    assert my_tool.secondary_structure(atoms) == "E" * 20
```

Build several structures in one test with the factory. Any keyword argument of `synth_pdb.generator.generate_pdb_content` works:

```python
def test_handles_caps_and_two_chains(synth_pdb_factory):
    capped = synth_pdb_factory(sequence="AAAAA", seed=1, cap_termini=True)
    dimer = synth_pdb_factory(sequence="ACDEF:GHIKL", seed=1)
    mixed = synth_pdb_factory(sequence="AAAAAAAAAA", seed=1, structure="1-5:alpha,6-10:beta")
    for structure in (capped, dimer, mixed):
        assert my_tool.load(structure.pdb) is not None
```

Test NMR tooling against restraints that match a known structure:

```python
def test_restraint_reader(synth_nef_file):
    restraints = my_nmr_tool.read_nef(synth_nef_file)
    assert len(restraints) > 0
```

## Good to know

- **Always pass a seed** when you build structures yourself. The fixtures use seed 0 unless you set one.
- **Structures are cached** for the whole test session, keyed by their arguments, so asking for the same structure in many tests costs nothing after the first build. The first build in a session takes a few seconds, while the geometry code is compiled; later ones take a fraction of a second.
- **NEF files** contain a creation timestamp, so they are not byte-identical between runs; their restraints are.
- **Outside pytest**, `synth_pdb.testing.make_structure(...)` and `synth_pdb.testing.write_nef_restraints(structure, path)` build the same objects.
- **To turn the plugin off**, run `pytest -p no:synth_pdb`. All its fixture names start with `synth_`, so they won't clash with your own.
- **Coordinates can change between synth-pdb versions** when the generator is improved; the changelog says when. To keep exact coordinates in a golden-file test, pin the synth-pdb version, or store the generated file alongside the test.
