# Test your structure code against known geometry

**For:** developers of software that reads or analyses protein structures. **Time:** 15 minutes. **You need:** Python 3.11+, pytest.

Real PDB entries make poor test inputs. They're large, they rarely have exactly the property a test needs, and you can't easily say what the right answer is. synth-pdb builds structures whose geometry you know in advance, so a test can check your code against a value that follows from how the structure was made.

In this tutorial you'll test a small analysis module four ways:

- against textbook values for helices and strands,
- across several random seeds,
- against a defect you put in yourself,
- on a multi-chain input.

## 1. Install

```bash
pip install synth-pdb pytest
```

synth-pdb registers a pytest plugin, so its fixtures are available in every test with no import or `conftest.py`. The [test-suite guide](../guides/testing.md) lists them all.

## 2. The code under test

Save this as `geometry_tools.py`. It stands in for your own code: a PDB reader, a measurement and a sanity check.

```python
"""A small structure-analysis module: the kind of code you'd want to test."""
import numpy as np


def read_ca(pdb_text):
    """Return {chain_id: (N, 3) array of CA coordinates} from PDB text."""
    chains = {}
    for line in pdb_text.splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            chains.setdefault(line[21], []).append(xyz)
    return {chain: np.array(xyz) for chain, xyz in chains.items()}


def rise_per_residue(ca):
    """Average advance along the chain axis per residue, in Å."""
    centered = ca - ca.mean(axis=0)
    axis = np.linalg.svd(centered)[2][0]
    projection = centered @ axis
    return abs(projection[-1] - projection[0]) / (len(ca) - 1)


def chain_breaks(ca, max_gap=4.2):
    """Indices i where CA(i) and CA(i+1) are too far apart to be bonded."""
    gaps = np.linalg.norm(np.diff(ca, axis=0), axis=1)
    return [int(i) for i in np.flatnonzero(gaps > max_gap)]
```

## 3. Start with the default structure

The `synth_pdb_structure` fixture is a 10-residue helix. Its `.sequence` says how many residues the reader should find:

```python
def test_reads_one_ca_per_residue(synth_pdb_structure):
    ca = read_ca(synth_pdb_structure.pdb)
    assert list(ca) == ["A"]
    assert len(ca["A"]) == len(synth_pdb_structure.sequence)
```

## 4. Test against textbook geometry

Each secondary structure advances along its axis by a known amount per residue: about 1.5 Å for an α-helix, 3.4 Å for a β-strand and 3.0–3.1 Å for a polyproline II helix. `synth_pdb_factory` builds any structure you ask for, so one parametrized test covers all three, on three seeds each:

```python
import pytest

PEPTIDE = "AEAAAKEAAAKEAAAKA"  # 17 residues


@pytest.mark.parametrize(
    "conformation, expected_rise",
    [("alpha", 1.5), ("beta", 3.4), ("ppii", 3.0)],
)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_rise_matches_textbook_values(synth_pdb_factory, conformation, expected_rise, seed):
    structure = synth_pdb_factory(sequence=PEPTIDE, conformation=conformation, seed=seed)
    ca = read_ca(structure.pdb)["A"]
    assert rise_per_residue(ca) == pytest.approx(expected_rise, abs=0.15)
```

On synth-pdb 2.6.0, seeds 0–4 measure 1.50–1.55 Å for the helix, 3.39–3.44 Å for the strand and 2.99–3.06 Å for PPII. Seeds change side-chain rotamers and small backbone details, so testing several of them checks that your code doesn't depend on one particular set of coordinates.

## 5. Put in a defect and check it's found

A check that has never failed might not work. Start from a clean strand, move part of it away, and assert that `chain_breaks` reports exactly where:

```python
def test_no_breaks_in_a_continuous_chain(synth_pdb_factory):
    structure = synth_pdb_factory(sequence=PEPTIDE, conformation="beta", seed=0)
    assert chain_breaks(read_ca(structure.pdb)["A"]) == []


def test_finds_a_break_we_put_there(synth_pdb_factory):
    structure = synth_pdb_factory(sequence=PEPTIDE, conformation="beta", seed=0)
    ca = read_ca(structure.pdb)["A"].copy()
    ca[9:] += [0.0, 0.0, 10.0]  # pull residues 10-17 away
    assert chain_breaks(ca) == [8]
```

The same pattern works for any detector: generate a clean structure, damage it in a known way, and check that your tool finds the damage.

## 6. Cover multi-chain input

A colon in the sequence starts a new chain. Readers that assume one chain often fail here:

```python
def test_keeps_chains_apart(synth_pdb_factory):
    dimer = synth_pdb_factory(sequence="ACDEFGHIK:LMNPQRSTV", seed=0)
    ca = read_ca(dimer.pdb)
    assert sorted(ca) == ["A", "B"]
    assert [len(xyz) for xyz in ca.values()] == [9, 9]
```

## 7. Run it

Put the tests in `test_geometry_tools.py`, with `import numpy as np`, `import pytest` and `from geometry_tools import chain_breaks, read_ca, rise_per_residue` at the top, then:

```bash
pytest -q
```

```text
.............                                                            [100%]
13 passed in 3.62s
```

The first structure in a session takes a few seconds while synth-pdb compiles its geometry code. After that, each structure is cached for the session, keyed by its arguments.

## Where to go next

- **More inputs to try:** `cap_termini=True` (ACE/NME caps), D-amino acids in three-letter codes (`"D-ALA-GLY-D-PHE"`), mixed structures (`structure="1-8:alpha,9-17:beta"`) and cyclic peptides. Any keyword argument of `synth_pdb.generator.generate_pdb_content` works in the factory.
- **NMR software:** the `synth_nef_file` fixture gives NOE restraints that match the structure. See the [NMR guide](../guides/nmr-spectroscopists.md).
- **Golden files:** coordinates can change between synth-pdb versions. To compare exact files, pin the version or commit the generated file next to the test.
