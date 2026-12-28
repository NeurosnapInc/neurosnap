"""Geometry and receptor-only chemistry for the site ranking model."""

import numpy as np
from scipy.spatial import cKDTree


def features(sites, xyz: np.ndarray, elements: np.ndarray, residues: np.ndarray) -> np.ndarray:
  """Return one row per site, with columns in the order used by WEIGHTS."""
  tree = cKDTree(xyz)
  hydrophobic = np.isin(residues, ["ALA", "VAL", "ILE", "LEU", "MET", "PHE", "TRP", "PRO"])
  polar = np.isin(elements, ["N", "O"])
  rows = []
  for site in sites:
    pts = site.points
    center = site.center
    local = tree.query_ball_point(center, 12)
    delta = xyz[local] - center
    distance = np.linalg.norm(delta, axis=1)
    unit = delta / np.maximum(distance[:, None], 1e-6)
    near = distance <= 7
    # Directional imbalance estimates opening size. Eigenvalues of the
    # contact normal tensor measure the spread of surface orientations.
    normals = unit[near]
    n = max(1, len(normals))
    spread = np.linalg.eigvalsh(normals.T @ normals / n)
    shape = np.linalg.eigvalsh((pts - center).T @ (pts - center) / len(pts))
    depth = np.linalg.norm(pts - center, axis=1)
    row = [
      site.depth,
      np.log1p(site.volume),
      np.log1p(site.score),
      float(site.kind == "cavity"),
      np.mean(depth <= 4),
      np.max(depth),
      np.trace(normals.T @ normals),
      np.linalg.norm(normals.sum(axis=0)) / n,
      *spread,
      *shape,
      shape[0] / max(shape[-1], 1e-6),
      distance.min(initial=12),
      np.sum(distance <= 5),
      np.sum(distance <= 9),
      len(distance),
      hydrophobic[local][near].sum() / n,
      polar[local][near].sum() / n,
    ]
    # Local curvature from changes in the nearest surface normal.
    neighbors = tree.query(pts, k=1)[1]
    vectors = pts - xyz[neighbors]
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-6)
    pairs = cKDTree(pts).query(pts, k=2)[1][:, 1] if len(pts) > 1 else [0]
    row.extend([np.mean(np.linalg.norm(vectors - vectors[pairs], axis=1)), len(np.unique(neighbors)) / len(pts)])
    rows.append(row)
  return np.asarray(rows, dtype=float).reshape(len(rows), len(WEIGHTS))


# Listwise fit on the Chen11 manifest. See scripts/train_pocket_rank.py.
WEIGHTS = np.array(
  [
    -0.02013421022746362,
    0.3235893902608949,
    0.7427114845041553,
    1.008781707513205,
    0.7575750354945318,
    0.34769585172155665,
    -0.03215701974555551,
    1.1133305599761116,
    -2.9184046767711163,
    4.780289200606957,
    -0.346241494222225,
    -0.8099109004882442,
    0.07490346893879513,
    -0.03533952510751321,
    2.135540951967254,
    -0.030575695516350643,
    0.12107319392565495,
    -0.014414956447888243,
    0.027781660417466734,
    -0.9477362762096757,
    -0.6808852376635744,
    -1.1373112469224007,
    -2.452627478705208,
  ]
)
