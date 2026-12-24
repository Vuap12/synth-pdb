# Build an ML benchmark with a difficulty dial

**For:** machine-learning researchers working on protein structure. **Time:** 15 minutes. **You need:** Python 3.11+ and NumPy.

Benchmarks built from real structures have fixed labels and fixed difficulty, and you rarely know how much label noise they contain. With synthetic structures you choose the labels, you know they are correct, and you can make the task harder one notch at a time.

In this tutorial you'll build a three-class task (α-helix, β-strand or polyproline II), with torsion-angle noise as the difficulty setting. You'll then use the benchmark to compare two feature sets. All of it runs in under a second on a laptop.

## 1. Install

```bash
pip install synth-pdb
```

## 2. Generate a labelled split

`BatchedGenerator` builds many structures of one sequence in a single vectorized pass. `conformation` sets the label. `drift` adds Gaussian noise, with that standard deviation in degrees, to every φ and ψ angle: at 0 the classes are ideal, and as it grows they blur into each other.

```python
import numpy as np
from synth_pdb.batch_generator import BatchedGenerator

CLASSES = ["alpha", "beta", "ppii"]
SEQUENCE = "ACDEFGHIKLMNPQRSTVWY"  # 20 residues


def make_split(drift, seed, n_per_class=300):
    """Distogram features and labels for 3 x n_per_class structures."""
    features, labels = [], []
    for label, conformation in enumerate(CLASSES):
        generator = BatchedGenerator(SEQUENCE, n_batch=n_per_class)
        batch = generator.generate_batch(
            seed=seed + label, conformation=conformation, drift=drift
        )
        is_ca = np.array(batch.atom_names) == "CA"
        ca = batch.coords[:, is_ca, :]  # (structures, residues, 3)
        distances = np.linalg.norm(ca[:, :, None] - ca[:, None], axis=-1)
        i, j = np.triu_indices(ca.shape[1], k=1)
        features.append(distances[:, i, j])  # upper triangle of the distogram
        labels.append(np.full(len(ca), label))
    return np.vstack(features), np.concatenate(labels)
```

Use different seeds for the training and test splits, so no structure appears in both:

```python
X_train, y_train = make_split(drift=20, seed=0)
X_test, y_test = make_split(drift=20, seed=100)
print(X_train.shape)  # (900, 190): 900 structures, 190 CA-CA distances each
```

The same seed always gives the same split, so you can publish a benchmark as a few lines of code plus a synth-pdb version, without shipping a dataset:

```python
a, _ = make_split(drift=20, seed=0)
b, _ = make_split(drift=20, seed=0)
assert np.array_equal(a, b)
```

## 3. A baseline model

Any classifier works. A nearest-centroid model keeps this tutorial to NumPy:

```python
def nearest_centroid(X_train, y_train, X_test):
    centroids = np.stack([X_train[y_train == c].mean(axis=0) for c in range(len(CLASSES))])
    return np.argmin(((X_test[:, None] - centroids[None]) ** 2).sum(axis=-1), axis=1)
```

## 4. Turn the dial

Measure test accuracy as the noise grows:

```python
for drift in [0, 10, 20, 40, 60, 80]:
    X_train, y_train = make_split(drift, seed=0)
    X_test, y_test = make_split(drift, seed=100)
    accuracy = (nearest_centroid(X_train, y_train, X_test) == y_test).mean()
    print(f"drift {drift:>2}°  accuracy {accuracy:.3f}")
```

```text
drift  0°  accuracy 1.000
drift 10°  accuracy 0.990
drift 20°  accuracy 0.900
drift 40°  accuracy 0.736
drift 60°  accuracy 0.611
drift 80°  accuracy 0.513
```

Chance is 0.333. The task goes from trivial to hard in even steps, and you decide where on that curve to test.

## 5. Use it to compare methods

A benchmark is useful when it separates good methods from weaker ones. Compare the full distogram with a single feature, the distance between the first and last residues:

```python
i, j = np.triu_indices(len(SEQUENCE), k=1)
end_to_end = np.flatnonzero((i == 0) & (j == len(SEQUENCE) - 1))

for drift in [0, 10, 20, 40, 60, 80]:
    X_train, y_train = make_split(drift, seed=0)
    X_test, y_test = make_split(drift, seed=100)
    one = (nearest_centroid(X_train[:, end_to_end], y_train, X_test[:, end_to_end]) == y_test).mean()
    full = (nearest_centroid(X_train, y_train, X_test) == y_test).mean()
    print(f"| {drift} | {one:.2f} | {full:.2f} |")
```

| Drift (°) | End-to-end distance only | Full distogram |
| ---: | ---: | ---: |
| 0 | 1.00 | 1.00 |
| 10 | 0.91 | 0.99 |
| 20 | 0.78 | 0.90 |
| 40 | 0.65 | 0.74 |
| 60 | 0.55 | 0.61 |
| 80 | 0.45 | 0.51 |

With ideal structures, both feature sets score 1.00. Only once noise is added does the richer feature set show its advantage. A benchmark fixed at one difficulty would miss this.

All numbers on this page are from synth-pdb 2.6.0.

## Where to go next

- **Harder tasks:** label each residue rather than each structure, using mixed structures such as `structure="1-8:alpha,9-12:typeI,13-20:beta"` with `synth_pdb.generator.generate_pdb_content`. Or vary the sequence as well as the conformation.
- **Other inputs:** `synth_pdb.distogram`, `synth_pdb.orientogram` and the [ML researchers guide](../guides/ml-researchers.md) cover distograms, 6D orientograms and zero-copy handover to PyTorch, JAX and MLX.
- **Scope:** synthetic structures are idealized. A model that does well here hasn't been shown to work on experimental data. Use this benchmark for controlled comparisons and ablations, and read [Scope and limitations](../science/scope-and-limitations.md).
