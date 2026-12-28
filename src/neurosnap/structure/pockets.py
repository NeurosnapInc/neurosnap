"""Detect cavities and pockets and trace solvent tunnels on a clearance grid."""

from dataclasses import dataclass, replace
from heapq import heappop, heappush
from itertools import product
from math import sqrt
from typing import Iterator, List, Literal, Sequence

import numpy as np
from scipy import ndimage
from scipy.optimize import minimize_scalar
from scipy.spatial import QhullError, Voronoi, cKDTree
from scipy.spatial.distance import cdist

from ._common import coord_matrix
from ._site_rank import WEIGHTS, features
from .analysis import _vdw_radius
from .structure import Structure


class _SearchLimitError(ValueError):
  """A grid or tunnel search would exceed its resource limit."""


@dataclass(frozen=True, eq=False)
class Pocket:
  """Connected probe centers with volume in Å³ and coordinates in Å.

  The center is the centroid of the (N, 3) points array and can lie outside
  a curved region.
  """

  kind: Literal["pocket", "cavity"]
  volume: float
  center: np.ndarray
  points: np.ndarray
  score: float = 0.0
  depth: float = 0.0

  def local_centers(self, radius: float = 4.0, limit: int = 3) -> np.ndarray:
    """Return up to limit probe-accessible seeds for distinct lobes.

    Rank points by occupied pocket volume within radius Å and suppress
    candidates closer than 1.5 radii to a previous seed. Break density
    ties by proximity to the region centroid.
    """
    if not np.isfinite(radius) or radius <= 0 or not isinstance(limit, (int, np.integer)) or limit < 1:
      raise ValueError("Require a finite positive radius and positive integer limit.")
    counts = cKDTree(self.points).query_ball_point(self.points, radius, return_length=True)
    candidates = np.lexsort((np.linalg.norm(self.points - self.center, axis=1), -counts))
    selected = []
    while candidates.size and len(selected) < limit:
      center = self.points[candidates[0]]
      selected.append(center)
      candidates = candidates[np.linalg.norm(self.points[candidates] - center, axis=1) >= 1.5 * radius]
    return np.asarray(selected)


def _exterior(free: np.ndarray) -> np.ndarray:
  """Flood face-connected free space from the padded outer face."""
  labels, _ = ndimage.label(free)
  return labels == labels[0, 0, 0]


def find_pockets(
  structure: Structure,
  *,
  spacing: float = 1.0,
  probe_radius: float = 1.4,
  outer_radius: float = 4.0,
  min_volume: float = 20.0,
  include_hetero: bool = False,
  ranking: Literal["volume", "sites", "learned"] = "volume",
) -> List[Pocket]:
  """Find cavities and surface pockets, optionally separating dense lobes.

  Parameters:
    structure: Single model. Hydrogen and deuterium are ignored.
    spacing: Grid step in Å. Halving it requires roughly eight times the memory.
    probe_radius: Small probe radius in Å. A cavity admits this probe but
      has no face-connected path to the exterior.
    outer_radius: Larger probe radius in Å. Pockets admit the small probe
      from outside. Their centers lie more than this radius from any
      exterior-accessible large probe center.
    min_volume: Minimum retained region volume in Å³.
    include_hetero: Include HETATM records (including waters and ligands).
    ranking: "volume" retains entire connected regions. "sites" partitions
      regions around local density peaks and ranks lobes by local free volume
      times the number of receptor atoms within 10 Å of the peak.
      "learned" reranks the same lobes with a listwise linear model.
      The minimum volume applies before and after partitioning.

  Returns:
    Regions of grid points accessible to the small probe, excluding bulk
    solvent. Narrow openings may change classification with grid resolution.
  """
  if ranking not in ("volume", "sites", "learned"):
    raise ValueError("ranking must be volume, sites or learned.")
  if not isinstance(structure, Structure):
    raise TypeError("find_pockets() expects a Structure.")
  if not np.isfinite([spacing, probe_radius, outer_radius, min_volume]).all() or not (
    spacing > 0 and 0 < probe_radius < outer_radius and min_volume >= 0
  ):
    raise ValueError("Require finite spacing > 0, 0 < probe_radius < outer_radius and min_volume >= 0.")

  coords, radii = _atoms(structure, include_hetero)
  if not len(coords):
    return []
  origin, clearance = _grid(coords, radii, spacing, outer_radius)
  small = clearance >= probe_radius
  large = clearance >= outer_radius
  del clearance
  accessible = _exterior(small)
  cavities = small & ~accessible
  # Exclude the volume swept by exterior large probes from the pocket mask.
  distance = ndimage.distance_transform_edt(~_exterior(large), sampling=spacing)
  pockets = accessible & (distance > outer_radius)

  tree = cKDTree(coords) if ranking != "volume" else None
  results = []
  for kind, mask in (("cavity", cavities), ("pocket", pockets)):
    labels, count = ndimage.label(mask)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    for label, box in enumerate(ndimage.find_objects(labels), 1):
      volume = float(sizes[label] * spacing**3)
      if volume < min_volume:
        continue
      indices = np.argwhere(labels[box] == label) + [s.start for s in box]
      points = origin + indices * spacing
      region = Pocket(kind, volume, points.mean(axis=0), points, volume)
      if tree is None:
        results.append(region)
      else:
        results.extend(_sites(region, tree, spacing, min_volume))
  if tree is not None and results:
    centers = np.array([region.center for region in results])
    indices = np.rint((centers - origin) / spacing).astype(int)
    depths = distance[tuple(indices.T)]
    results = [replace(region, depth=float(depth)) for region, depth in zip(results, depths)]
  if ranking == "learned" and results:
    ann = structure.atom_annotations[_heavy_mask(structure, include_hetero)]
    values = features(results, coords, ann["element"], ann["res_name"]) @ WEIGHTS
    results = [replace(r, score=float(score)) for r, score in zip(results, values)]
  return sorted(results, key=lambda region: region.score, reverse=True)


def _sites(region: Pocket, tree: cKDTree, spacing: float, min_volume: float) -> Iterator[Pocket]:
  """Assign each voxel to the closest density peak, retaining connected lobes."""
  seeds = region.local_centers(limit=8)
  labels = cKDTree(seeds).query(region.points)[1]
  for i, seed in enumerate(seeds):
    points = region.points[labels == i]
    if len(points) * spacing**3 < min_volume:
      continue
    # A Euclidean partition can cut across a bent channel. Keep the
    # connected piece containing the seed to avoid scoring detached tails.
    origin = points.min(axis=0)
    indices = np.rint((points - origin) / spacing).astype(int)
    mask = np.zeros(indices.max(axis=0) + 1, dtype=bool)
    mask[tuple(indices.T)] = True
    parts, count = ndimage.label(mask)
    if count > 1:
      part = parts[tuple(np.rint((seed - origin) / spacing).astype(int))]
      points = points[parts[tuple(indices.T)] == part]
    volume = len(points) * spacing**3
    if volume >= min_volume:
      local = np.count_nonzero(np.linalg.norm(points - seed, axis=1) <= 4) * spacing**3
      score = local * len(tree.query_ball_point(seed, 10))
      yield Pocket(region.kind, volume, points.mean(axis=0), points, score)


def _heavy_mask(structure: Structure, include_hetero: bool) -> np.ndarray:
  annotations = structure.atom_annotations
  elements = np.char.upper(np.char.strip(annotations["element"]))
  keep = ~np.isin(elements, ["H", "D"])
  if not include_hetero:
    keep &= ~annotations["hetero"]
  return keep


def _atoms(structure, include_hetero):
  keep = _heavy_mask(structure, include_hetero)
  elements = structure.atom_annotations["element"]
  coords = coord_matrix(structure)[keep].astype(float)
  if not np.isfinite(coords).all():
    raise ValueError("Atom coordinates must be finite.")
  radii = np.array([_vdw_radius(element) for element in elements[keep]])
  return coords, radii


def _grid(coords, radii, spacing, outer_radius, anchor=None):
  """Surface clearance truncated at the outer probe radius."""
  padding = radii.max() + outer_radius + spacing
  origin = coords.min(axis=0) - padding
  if anchor is not None:
    origin -= np.remainder(origin - anchor, spacing)
  shape = np.ceil((coords.max(axis=0) - origin + padding) / spacing) + 1
  if shape.prod() > 16_000_000:
    raise _SearchLimitError("Grid exceeds 16 million voxels. Increase spacing or select a smaller structure.")

  # Rasterize only each atom's local bounding box.
  clearance = np.full(tuple(shape.astype(int)), outer_radius, dtype=float)
  axes = [np.arange(n) * spacing for n in clearance.shape]
  for xyz, radius in zip(coords - origin, radii):
    reach = radius + outer_radius
    lo = np.ceil((xyz - reach) / spacing).astype(int)
    hi = np.floor((xyz + reach) / spacing).astype(int) + 1
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    x, y, z = [(axis[s] - c) ** 2 for axis, s, c in zip(axes, box, xyz)]
    dist2 = x[:, None, None] + y[None, :, None] + z
    np.minimum(clearance[box], np.sqrt(dist2) - radius, out=clearance[box])
  return origin, clearance


@dataclass(frozen=True, eq=False)
class Tunnel:
  """A path to bulk solvent. Lengths, coordinates and clearances are in Å.

  Each entry of segment_radii is the minimum clearance along the entire
  segment between two consecutive points. Cost sums segment length divided
  by squared minimum clearance, capped at the outer radius.
  """

  points: np.ndarray
  segment_radii: np.ndarray
  cost: float

  @property
  def length(self) -> float:
    """Total path length in Å."""
    return float(np.linalg.norm(np.diff(self.points, axis=0), axis=1).sum())

  @property
  def bottleneck_radius(self) -> float:
    """Smallest clearance along the path in Å."""
    return float(self.segment_radii.min())

  @property
  def curvature(self) -> float:
    """Path length divided by the straight-line distance between endpoints."""
    return self.length / float(np.linalg.norm(self.points[-1] - self.points[0]))


def _segment_radii(points, coords, radii):
  """Exact closest approach of each straight segment to any atomic sphere."""

  # Squared distance along a segment is a quadratic. Vectorize all
  # projections using the two endpoint distances and the segment length.
  d2 = cdist(points, coords, "sqeuclidean")
  length2 = np.sum(np.diff(points, axis=0) ** 2, axis=1)[:, None]
  linear = d2[:-1] - d2[1:] + length2
  t = np.clip(linear / (2 * np.maximum(length2, 1e-30)), 0, 1)
  nearest = d2[:-1] - t * (linear - t * length2)
  return (np.sqrt(np.maximum(0, nearest)) - radii).min(axis=1)


def _straighten(points, widths, coords, radii):
  """Shorten grid bends only when the original local bottleneck is preserved."""
  keep = [0]
  new_widths = []
  while keep[-1] < len(widths):
    i = keep[-1]
    # Limit the lookahead to bound work on long channels.
    for j in range(min(i + 6, len(widths)), i + 1, -1):
      width = _segment_radii([points[i], points[j]], coords, radii)[0]
      if width >= widths[i:j].min():
        break
    else:
      j, width = i + 1, widths[i]
    keep.append(j)
    new_widths.append(width)
  return points[keep], np.array(new_widths)


def _routes(clearance, exterior, start, spacing, probe, shell, blocked, penalty, mouths):
  """Lazy Dijkstra on flat indices. Never cross a solvent endpoint."""

  widths = memoryview(clearance.ravel())
  bulk = memoryview(exterior.ravel())
  strides = np.array(clearance.strides) // clearance.itemsize
  offsets = [(int(strides @ d), spacing * sqrt(sum(x * x for x in d))) for d in product((-1, 0, 1), repeat=3) if any(d)]
  source = int(np.ravel_multi_index(start, clearance.shape))
  best = {source: 0.0}
  parents = {}
  queue = [(0.0, source)]
  horizon = float("inf")
  while queue:
    cost, u = heappop(queue)
    if cost > horizon:
      break
    if cost != best[u]:
      continue
    if u in mouths and u != source:
      continue
    if bulk[u]:
      horizon = min(horizon, cost + 14 / shell**2)
      path = [u]
      while path[-1] != source:
        path.append(parents[path[-1]])
      yield cost, path[::-1]
      continue
    # Padding is at least one full step beyond every expanded atom.
    width = widths[u]
    for delta, length in offsets:
      v = u + delta
      if widths[v] < probe or (blocked and (u, v) in blocked):
        continue
      new = cost + length * penalty.get(v, 1.0) / min(width, widths[v]) ** 2
      if new < best.get(v, horizon):
        best[v] = new
        parents[v] = u
        heappush(queue, (new, v))
    if len(best) > 500_000:
      raise _SearchLimitError("Tunnel search exceeds 500,000 nodes. Increase spacing or select a smaller structure.")


def _polish(points, widths, coords, radii, spacing):
  """Refine the narrowest bend using local Voronoi vertices and half steps."""
  if len(points) < 3:
    return points, widths

  i = int(np.clip(np.argmin(widths) + 1, 1, len(points) - 2))
  a, p, b = points[i - 1 : i + 2].copy()
  nearest = np.argsort(np.linalg.norm(coords - p, axis=1))[:16]
  candidates = [p + step for step in np.vstack((np.eye(3), -np.eye(3))) * spacing / 2]
  if len(nearest) >= 5:
    try:
      vertices = Voronoi(coords[nearest]).vertices
      candidates.extend(vertices[np.linalg.norm(vertices - p, axis=1) <= spacing])
    except QhullError:
      pass
  # Optimize the bend in continuous space, checking both full segments.
  candidates.append((a + b) / 2)
  best = min(widths[i - 1 : i + 1])
  for candidate in candidates:
    if min(np.linalg.norm(candidate - a), np.linalg.norm(candidate - b)) < 1e-6:
      continue
    if np.linalg.norm(candidate - a) + np.linalg.norm(candidate - b) > np.linalg.norm(p - a) + np.linalg.norm(p - b) + 0.25 * spacing:
      continue
    trial = _segment_radii([a, candidate, b], coords, radii)
    if min(trial) > best + 1e-6:
      best = min(trial)
      points[i] = candidate
      widths[i - 1 : i + 1] = trial
  if best > min(_segment_radii([a, p, b], coords, radii)):
    # A continuous line search can improve the discrete Voronoi proposal.
    direction = points[i] - p

    def objective(t):
      return -min(_segment_radii([a, p + t * direction, b], coords, radii))

    optimum = minimize_scalar(objective, bounds=(0, 1), method="bounded", options={"xatol": 0.02})
    if -optimum.fun > best:
      points[i] = p + optimum.x * direction
      widths[i - 1 : i + 1] = _segment_radii([a, points[i], b], coords, radii)
  return points, widths


def _profile(points):
  """Sample at equal arc fractions to compare routes of different lengths."""
  length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
  return np.array([np.interp(np.linspace(0, length[-1], 12), length, x) for x in points.T]).T


def _trace(origin, clearance, exterior, index, start, coords, radii, spacing, probe, shell, limit):
  results = []
  blocked = set()
  penalty = {}
  mouths = set()
  profiles = []
  tree = cKDTree(coords)
  for sweep in range(2):
    while True:
      retry = False
      for cost, route in _routes(clearance, exterior, index, spacing, probe, shell, blocked, penalty, mouths):
        endpoint = origin + spacing * np.array(np.unravel_index(route[-1], clearance.shape))
        separation = max(2 * spacing, min(shell, 0.35 * np.linalg.norm(endpoint - start)))
        if any(np.linalg.norm(endpoint - t.points[-1]) < separation for t in results):
          continue
        points = origin + spacing * np.array(np.unravel_index(route, clearance.shape)).T
        points[0] = start
        # Avoid branches which diverge only after entering the same mouth.
        if any(np.linalg.norm(points[1:] - t.points[-1], axis=1).min() < 0.75 * separation for t in results):
          continue
        raw = _profile(points)
        if any(np.linalg.norm(raw - other, axis=1).mean() < 0.65 * separation for other in profiles):
          mouths.add(route[-1])
          continue
        # Restrict exact segment checks to a conservative ball enclosing
        # the path, its possible refinement and the nearest surface.
        span = np.linalg.norm(points - start, axis=1).max() + 2 * spacing
        ids = tree.query_ball_point(start, 2 * span + tree.query(start)[0] + radii.max())
        xyz, vdw = coords[ids], radii[ids]
        widths = _segment_radii(points, xyz, vdw)
        bad = np.flatnonzero(widths < probe)
        if len(bad):
          for i in bad:
            blocked.add((route[i], route[i + 1]))
            blocked.add((route[i + 1], route[i]))
          retry = True
          break
        points, widths = _straighten(points, widths, xyz, vdw)
        profile = _profile(points)
        if any(np.linalg.norm(profile - other, axis=1).mean() < 0.65 * separation for other in profiles):
          mouths.add(route[-1])
          continue
        points, widths = _polish(points, widths, xyz, vdw, spacing)
        profiles.append(_profile(points))
        # Score the final geometry independently of diversity penalties.
        score = float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1) / np.minimum(widths, shell) ** 2))
        results.append(Tunnel(points, widths, score))
        # Prune exploration around this opening, including in later sweeps.
        reach = max(1, int(np.ceil(0.75 * separation / spacing)))
        offsets = np.indices((2 * reach + 1,) * 3).reshape(3, -1).T - reach
        near = offsets[np.linalg.norm(offsets, axis=1) * spacing < 0.75 * separation]
        mouth = near + np.unravel_index(route[-1], clearance.shape)
        mouths.update(np.ravel_multi_index(mouth.T, clearance.shape, mode="clip"))
        # Close the channel cross section one shell radius before the
        # exit, unless that would exclude the starting neighborhood.
        if np.linalg.norm(endpoint - start) > 2 * shell:
          throat = points[np.argmin(abs(np.linalg.norm(points - endpoint, axis=1) - shell))]
          center = np.rint((throat - origin) / spacing).astype(int)
          if np.linalg.norm(throat - start) > shell:
            mouths.update(np.ravel_multi_index((center + near).T, clearance.shape, mode="clip"))
        if len(results) >= limit:
          return sorted(results, key=lambda t: t.cost)
      if not retry:
        break
    if not results or sweep:
      break
    # A second shortest-path tree penalizes previously traversed branches.
    for t in results:
      for a, b in zip(t.points, t.points[1:]):
        samples = np.linspace(a, b, 2 + int(np.linalg.norm(b - a) / spacing))
        nodes = np.rint((samples - origin) / spacing).astype(int)
        for node in np.ravel_multi_index(nodes.T, clearance.shape):
          penalty[node] = 4.0
  return sorted(results, key=lambda t: t.cost)


def _refine_start(start, index, radius, spacing, clearance, exterior, coords, radii, probe):
  """Balance clearance against moving toward a sparsely enclosed mouth."""
  steps = int(min(radius / spacing, max(clearance.shape)))
  low = np.maximum(0, np.array(index) - steps)
  box = tuple(slice(a, b + steps + 1) for a, b in zip(low, index))
  nodes = np.argwhere((clearance[box] >= probe) & ~exterior[box]) + low
  offsets = (nodes - index) * spacing
  distances = np.linalg.norm(offsets, axis=1)
  widths = clearance[tuple(nodes.T)]
  contacts = cKDTree(coords).query_ball_point(start + offsets, 8, return_length=True)
  merit = widths - 0.15 * distances + 0.04 * contacts
  for i in np.lexsort((distances, -merit)):
    if distances[i] > radius or widths[i] < clearance[index]:
      continue
    if distances[i] == 0:
      break
    point = start + offsets[i]
    if _segment_radii([start, point], coords, radii)[0] >= probe:
      return tuple(nodes[i]), point
  return index, start


def find_tunnels(
  structure: Structure,
  start: Sequence[float],
  *,
  spacing: float = 0.75,
  probe_radius: float = 0.9,
  outer_radius: float = 3.0,
  max_tunnels: int = 12,
  start_radius: float = 0.0,
  adaptive: bool = True,
  include_hetero: bool = False,
) -> List[Tunnel]:
  """Trace low-cost paths from a Cartesian point to exterior large-probe space.

  The grid is anchored at start. With positive start_radius, search
  within that distance for a wider probe position outside bulk solvent.
  Only shifts with a collision-free straight connection are allowed.
  The path starts at the refined point and omits the shift. Default zero
  preserves the supplied coordinates. Returns an empty list for a sealed region
  or a final starting point already in bulk solvent. A start overlapping an atom after
  expansion by the probe radius raises ValueError. Distances are in Å.
  With adaptive=True, a failed interior search retries at two-thirds spacing.
  Exit separation adapts to path displacement and grid step. Alternative
  paths can share part of a channel. The input model is never modified.
  """
  if not isinstance(structure, Structure):
    raise TypeError("find_tunnels() expects a Structure.")
  start = np.asarray(start, dtype=float)
  if start.shape != (3,) or not np.isfinite(start).all():
    raise ValueError("start must contain three finite coordinates.")
  if not np.isfinite([spacing, probe_radius, outer_radius]).all() or not (spacing > 0 and 0 < probe_radius < outer_radius):
    raise ValueError("Require finite spacing > 0 and 0 < probe_radius < outer_radius.")
  if not np.isfinite(start_radius) or start_radius < 0:
    raise ValueError("start_radius must be finite and nonnegative.")
  if not isinstance(max_tunnels, (int, np.integer)) or max_tunnels < 1:
    raise ValueError("max_tunnels must be a positive integer.")
  coords, radii = _atoms(structure, include_hetero)
  if not len(coords):
    return []
  padding = radii.max() + outer_radius
  if np.any(start < coords.min(axis=0) - padding) or np.any(start > coords.max(axis=0) + padding):
    return []
  if (np.linalg.norm(coords - start, axis=1) - radii).min() < probe_radius:
    raise ValueError("The probe overlaps an atom at start.")
  # Retry narrow connections at a finer resolution if the grid fits.
  for step in [spacing, spacing * 2 / 3] if adaptive else [spacing]:
    try:
      grid = _TunnelGrid(coords, radii, step, outer_radius, start)
      paths = grid.trace(start, probe_radius, start_radius, max_tunnels)
    except _SearchLimitError:
      if step != spacing:
        return []
      raise
    if paths or grid.bulk_start:
      return paths
    del grid
  return []


class _TunnelGrid:
  """Reusable clearance field for starts on a single anchored lattice."""

  def __init__(self, coords, radii, spacing, outer_radius, anchor):
    self.coords, self.radii = coords, radii
    self.spacing, self.outer_radius = spacing, outer_radius
    self.origin, self.clearance = _grid(coords, radii, spacing, outer_radius, anchor=anchor)
    self.exterior = _exterior(self.clearance >= outer_radius)

  def trace(self, start, probe_radius, start_radius, max_tunnels):
    origin, clearance, exterior = self.origin, self.clearance, self.exterior
    coords, radii = self.coords, self.radii
    spacing, outer_radius = self.spacing, self.outer_radius
    index = tuple(np.rint((start - origin) / spacing).astype(int))
    if not np.allclose(start, origin + spacing * np.array(index), rtol=0, atol=1e-6):
      raise ValueError("Start must align with the grid.")
    if start_radius:
      index, start = _refine_start(start, index, start_radius, spacing, clearance, exterior, coords, radii, probe_radius)
    self.bulk_start = bool(exterior[index])
    if self.bulk_start:
      return []
    return _trace(origin, clearance, exterior, index, start, coords, radii, spacing, probe_radius, outer_radius, max_tunnels)
