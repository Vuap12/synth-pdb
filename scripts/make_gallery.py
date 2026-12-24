#!/usr/bin/env python3
"""Regenerate the documentation gallery images in docs/images/gallery/.

Each image is built from a fixed seed with the same command the gallery
page (docs/examples/gallery.md) shows, then rendered headlessly, so the
whole set can be rebuilt after a geometry change instead of ageing in
place.

What it needs:

- matplotlib, for rendering (in the ``dev`` and ``full`` extras:
  ``pip install -e ".[dev]"``). PyMOL would render prettier cartoons,
  but it is not a project dependency and cannot run headlessly in CI;
  matplotlib is already required for the other figures.
- OpenMM (the ``physics`` extra) for the examples the gallery page
  minimizes: leucine zipper, zinc finger and collagen.

Usage, from the repository root:

    python scripts/make_gallery.py             # rebuild every image
    python scripts/make_gallery.py --only zinc_finger
    python scripts/make_gallery.py --check     # sizes only, writes nothing

Structure images are written at 481x504 (cryo_em.png at 484x500), the
sizes the gallery has always used; the SAXS plot is 2400x1500.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
# Run from a checkout without installing first, like the other scripts.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
GALLERY_DIR = ROOT / "docs" / "images" / "gallery"

STRUCTURE_SIZE = (481, 504)
CRYO_EM_SIZE = (484, 500)
SAXS_SIZE = (2400, 1500)


@dataclass(frozen=True)
class GalleryItem:
    """One gallery image: the gallery page's command, plus a fixed seed."""

    name: str
    title: str
    seed: int
    size: tuple[int, int] = STRUCTURE_SIZE
    kind: str = "structure"  # structure | cryo-em | saxs
    generate_kwargs: dict[str, Any] = field(default_factory=dict)


# The commands mirror docs/examples/gallery.md; only the seed is added,
# so a reader who runs the documented command with --seed gets the
# structure in the picture.
ITEMS: tuple[GalleryItem, ...] = (
    GalleryItem(
        "alpha_helix",
        "Alpha helix",
        seed=42,
        generate_kwargs={"length": 20, "conformation": "alpha"},
    ),
    GalleryItem(
        "beta_sheet",
        "Beta sheet",
        seed=42,
        generate_kwargs={"length": 20, "conformation": "beta"},
    ),
    GalleryItem(
        "random_coil",
        "Random coil",
        seed=42,
        generate_kwargs={"length": 20, "conformation": "random"},
    ),
    GalleryItem(
        "leucine_zipper",
        "Leucine zipper",
        seed=42,
        generate_kwargs={
            "sequence_str": "LKELEKELEKELEKELEKELEKEL",
            "conformation": "alpha",
            "minimize_energy": True,
        },
    ),
    GalleryItem(
        "zinc_finger",
        "Zinc finger",
        seed=42,
        generate_kwargs={
            "sequence_str": "CPHCGKSFSQKSDLVKHQRT",
            "structure": "1-10:beta,11-20:alpha",
            "metal_ions": "auto",
            "minimize_energy": True,
        },
    ),
    GalleryItem(
        "collagen",
        "Collagen triple helix",
        seed=42,
        generate_kwargs={
            "sequence_str": "GPPGPPGPPGPPGPPGPPGPP",
            "conformation": "polyproline",
            "minimize_energy": True,
        },
    ),
    GalleryItem(
        "cryo_em",
        "Cryo-EM density (4.0 A)",
        seed=42,
        size=CRYO_EM_SIZE,
        kind="cryo-em",
        generate_kwargs={"sequence_str": "MEELQK", "conformation": "alpha"},
    ),
    GalleryItem(
        "saxs_profile",
        "SAXS profile",
        seed=42,
        size=SAXS_SIZE,
        kind="saxs",
        generate_kwargs={
            "sequence_str": "NSDSECPLSHDGYCLHDGVCMYIEALDKY",
            "conformation": "random",
        },
    ),
)


@dataclass
class Atom:
    name: str
    element: str
    residue: int
    coord: np.ndarray


def parse_atoms(pdb_text: str) -> list[Atom]:
    """ATOM/HETATM records, in file order."""
    atoms = []
    for line in pdb_text.splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        name = line[12:16].strip()
        element = line[76:78].strip() or "".join(c for c in name if c.isalpha())[:1]
        atoms.append(
            Atom(
                name=name,
                element=element.upper(),
                residue=int(line[22:26]),
                coord=np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])]),
            )
        )
    if not atoms:
        raise ValueError("generated structure contains no atoms")
    return atoms


def orient(coords: np.ndarray) -> np.ndarray:
    """Centre on the centroid and rotate onto the principal axes.

    The longest axis ends up horizontal, so an extended strand fills the
    frame instead of running out of it. Axis signs are pinned (largest
    loading positive) so the same seed always renders the same way up.
    """
    centred = coords - coords.mean(axis=0)
    _, _, axes = np.linalg.svd(centred, full_matrices=False)
    for axis in axes:
        if axis[np.argmax(np.abs(axis))] < 0:
            axis *= -1
    oriented = centred @ axes.T
    # Tilt the long axis across the frame: a horizontal strand in a
    # near-square image leaves most of the frame empty.
    angle = np.radians(38)
    rotation = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle), np.cos(angle), 0],
            [0, 0, 1],
        ]
    )
    return oriented @ rotation.T


def _smooth_trace(points: np.ndarray, samples_per_segment: int = 12) -> np.ndarray:
    """Catmull-Rom spline through the CA positions, ribbon-like.

    A straight segment per residue reads as a zigzag; the gallery's old
    renders were ribbons, and a spline through the same CA trace is the
    closest matplotlib gets without a molecular renderer.
    """
    if len(points) < 3:
        return points
    padded = np.vstack([points[0], points, points[-1]])
    segments = []
    for index in range(len(padded) - 3):
        p0, p1, p2, p3 = padded[index : index + 4]
        t = np.linspace(0, 1, samples_per_segment, endpoint=False)[:, None]
        segments.append(
            0.5
            * (
                2 * p1
                + (-p0 + p2) * t
                + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2
                + (-p0 + 3 * p1 - 3 * p2 + p3) * t**3
            )
        )
    segments.append(points[-1:])
    return np.vstack(segments)


def _figure(size: tuple[int, int]):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    width, height = size
    return plt.figure(figsize=(width / 100, height / 100), dpi=100)


def render_structure(item: GalleryItem, atoms: list[Atom], output: Path) -> None:
    """Project onto the two principal axes and draw the CA spline.

    A 2D projection of the oriented structure fills the frame the way
    the old ribbon screenshots did; a matplotlib 3D axis pads a long,
    thin structure into the middle third of a near-square image.
    Depth is kept as transparency: atoms further back are fainter.
    """
    fig = _figure(item.size)
    axis = fig.add_subplot(111)

    coords = orient(np.array([atom.coord for atom in atoms]))
    for atom, coord in zip(atoms, coords):
        atom.coord = coord
    depth = coords[:, 2]
    span = depth.max() - depth.min() or 1.0
    alpha = 0.08 + 0.3 * (depth - depth.min()) / span
    axis.scatter(coords[:, 0], coords[:, 1], s=5, c="#9ca3af", alpha=alpha)

    ca = [atom.coord for atom in atoms if atom.name == "CA"]
    if len(ca) > 1:
        trace = _smooth_trace(np.array(ca))
        colours = np.linspace(0, 1, len(trace))
        for start in range(len(trace) - 1):
            segment = trace[start : start + 2]
            axis.plot(
                segment[:, 0],
                segment[:, 1],
                color=_viridis(colours[start]),
                linewidth=10,
                solid_capstyle="round",
            )
    # Metal ions get a sphere a reader can actually see.
    for atom in atoms:
        if atom.element in {"ZN", "MG", "CA", "FE", "MN", "CU", "NI", "CO"}:
            axis.scatter(
                [atom.coord[0]],
                [atom.coord[1]],
                s=260,
                c="#f59e0b",
                edgecolors="#92400e",
                zorder=5,
            )

    axis.set_aspect("equal")
    for setter, low, high in (
        (axis.set_xlim, coords[:, 0].min(), coords[:, 0].max()),
        (axis.set_ylim, coords[:, 1].min(), coords[:, 1].max()),
    ):
        pad = max((high - low) * 0.1, 1.5)
        setter(low - pad, high + pad)
    axis.set_axis_off()
    # The title lives inside the figure with room reserved for it; the
    # old random_coil.png clipped it at the edge.
    axis.set_title(item.title, fontsize=14, pad=10)
    fig.tight_layout(pad=0.4)
    fig.savefig(output)
    _close(fig)


def _viridis(value: float):
    import matplotlib

    return matplotlib.colormaps["viridis"](value)


def _close(fig) -> None:
    import matplotlib.pyplot as plt

    plt.close(fig)


def render_cryo_em(item: GalleryItem, atoms: list[Atom], output: Path) -> None:
    """A central slice through a Gaussian density map at 4 A resolution."""
    coords = orient(np.array([atom.coord for atom in atoms]))
    sigma = 4.0 / 2.355  # resolution as a full width at half maximum
    pad = 6.0
    low = coords.min(axis=0) - pad
    high = coords.max(axis=0) + pad
    grid = 128
    xs = np.linspace(low[0], high[0], grid)
    ys = np.linspace(low[1], high[1], grid)
    # Density in the plane through the centroid, summed over all atoms.
    xx, yy = np.meshgrid(xs, ys)
    density = np.zeros_like(xx)
    for x, y, z in coords:
        density += np.exp(-((xx - x) ** 2 + (yy - y) ** 2 + z**2) / (2 * sigma**2))

    fig = _figure(item.size)
    axis = fig.add_subplot(111)
    axis.imshow(
        density,
        origin="lower",
        extent=(low[0], high[0], low[1], high[1]),
        cmap="viridis",
    )
    axis.set_xlabel("x (A)")
    axis.set_ylabel("y (A)")
    axis.set_title(item.title, fontsize=12)
    fig.tight_layout(pad=0.6)
    fig.savefig(output)
    _close(fig)


# Scattering factors approximated by atomic number; enough for a gallery
# profile, and the same Debye sum the gallery page describes.
_ATOMIC_NUMBERS = {"H": 1, "C": 6, "N": 7, "O": 8, "S": 16, "P": 15, "ZN": 30}


def saxs_profile(atoms: list[Atom], q_max: float = 0.4, points: int = 200):
    """I(q) from the Debye formula over the generated structure."""
    heavy = [atom for atom in atoms if atom.element != "H"] or atoms
    coords = np.array([atom.coord for atom in heavy])
    factors = np.array([_ATOMIC_NUMBERS.get(atom.element, 6) for atom in heavy], dtype=float)
    distances = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    weights = np.outer(factors, factors)
    q_values = np.linspace(0.01, q_max, points)
    intensity = []
    for q in q_values:
        qr = q * distances
        intensity.append(float(np.sum(weights * np.sinc(qr / np.pi))))
    return q_values, np.array(intensity)


def render_saxs(item: GalleryItem, atoms: list[Atom], output: Path) -> None:
    q_values, intensity = saxs_profile(atoms)
    width, height = item.size
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(width / 200, height / 200), dpi=200)
    axis = fig.add_subplot(111)
    axis.semilogy(q_values, intensity / intensity[0], color="#4f46e5", linewidth=2)
    axis.set_xlabel("q (1/A)")
    axis.set_ylabel("I(q) / I(0)")
    axis.set_title(item.title)
    axis.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output)
    _close(fig)


RENDERERS = {
    "structure": render_structure,
    "cryo-em": render_cryo_em,
    "saxs": render_saxs,
}


def build_item(item: GalleryItem, output_dir: Path) -> Path:
    from synth_pdb.generator import generate_pdb_content

    content = generate_pdb_content(seed=item.seed, **item.generate_kwargs)
    if isinstance(content, bytes):
        content = content.decode("utf-8")
    atoms = parse_atoms(content)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{item.name}.png"
    RENDERERS[item.kind](item, atoms, output)
    return output


def png_size(path: Path) -> tuple[int, int]:
    """Width and height from the PNG header, without an imaging library."""
    import struct

    header = path.read_bytes()[:24]
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path} is not a PNG")
    return struct.unpack(">II", header[16:24])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--only",
        action="append",
        choices=[item.name for item in ITEMS],
        help="rebuild only this image (repeatable)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=GALLERY_DIR,
        help="where to write the images (default: docs/images/gallery)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the existing images are at their expected sizes; write nothing",
    )
    args = parser.parse_args(argv)

    items = [item for item in ITEMS if not args.only or item.name in args.only]
    if args.check:
        failed = False
        for item in items:
            path = args.output_dir / f"{item.name}.png"
            if not path.exists():
                print(f"MISSING {path}")
                failed = True
            elif png_size(path) != item.size:
                print(f"WRONG SIZE {path}: {png_size(path)}, expected {item.size}")
                failed = True
            else:
                print(f"ok {path.name} {item.size[0]}x{item.size[1]}")
        return 1 if failed else 0

    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print(
            'make_gallery.py needs matplotlib: pip install -e ".[dev]"',
            file=sys.stderr,
        )
        return 2

    for item in items:
        output = build_item(item, args.output_dir)
        size = png_size(output)
        status = "ok" if size == item.size else f"WRONG SIZE {size}"
        print(f"{status} {output} (seed {item.seed})")
        if size != item.size:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
