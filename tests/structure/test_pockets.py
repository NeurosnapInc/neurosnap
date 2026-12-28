"""Geometry and input checks for the two-probe detector."""

from itertools import product

import numpy as np
import pytest

from neurosnap.structure import find_pockets, find_tunnels
from tests._structure_test_utils import make_structure


def shell(open_top=False, offset=0, hetero=False, open_bottom=False):
  atoms = []
  for x, y, z in product(range(-6, 7, 2), repeat=3):
    if max(abs(x), abs(y), abs(z)) != 6:
      continue
    if ((open_top and z == 6) or (open_bottom and z == -6)) and max(abs(x), abs(y)) < 4:
      continue
    atoms.append(("CA", "ALA", "A", len(atoms) + 1, x + offset, y, z, "C"))
  return make_structure(atoms, hetero=hetero)


@pytest.mark.parametrize("open_top, kind", [(False, "cavity"), (True, "pocket")])
def test_probe_access(open_top, kind):
  regions = find_pockets(shell(open_top), spacing=0.5)
  assert len(regions) == 1
  region = regions[0]
  assert region.kind == kind
  assert region.volume == len(region.points) * 0.5**3
  np.testing.assert_allclose(region.center, region.points.mean(axis=0))
  assert np.linalg.norm(region.center) < 2
  assert not find_pockets(shell(open_top), spacing=0.5, min_volume=region.volume + 1)


def test_hetero_and_translation():
  shifted = shell(offset=20, hetero=True)
  assert not find_pockets(shifted)
  result = find_pockets(shifted, include_hetero=True)
  np.testing.assert_allclose(result[0].points, find_pockets(shell())[0].points + [20, 0, 0])


def test_convex_surface():
  assert not find_pockets(make_structure([("CA", "ALA", "A", 1, 0, 0, 0, "C")]))


@pytest.mark.parametrize("options", [{"spacing": 0}, {"outer_radius": 1.4}, {"probe_radius": -1}, {"min_volume": np.nan}, {"spacing": 0.01}])
def test_invalid_parameters(options):
  with pytest.raises(ValueError):
    find_pockets(shell(), **options)


def test_local_centers_are_separated_and_accessible():
  region = find_pockets(shell())[0]
  seeds = region.local_centers(radius=2, limit=2)
  assert seeds.shape == (2, 3)
  assert np.linalg.norm(seeds[0] - seeds[1]) >= 3
  for seed in seeds:
    assert np.any(np.all(region.points == seed, axis=1))
  with pytest.raises(ValueError):
    region.local_centers(radius=0)


def test_straight_tunnel():
  model = shell(open_top=True, offset=20)
  paths = find_tunnels(model, [20, 0, 0])
  assert len(paths) == 1
  path = paths[0]
  np.testing.assert_allclose(path.points[0], [20, 0, 0])
  np.testing.assert_allclose(path.points[-1], [20, 0, 9])
  assert path.length == 9
  assert path.curvature == 1
  # The closest carbon centers are 4 Å from the axis.
  assert path.bottleneck_radius == pytest.approx(4 - 1.7)
  assert len(path.segment_radii) == len(path.points) - 1


def test_opposite_exits():
  model = shell(open_top=True, open_bottom=True)
  paths = find_tunnels(model, [0, 0, 0], max_tunnels=2)
  assert len(paths) == 2
  assert paths[0].cost <= paths[1].cost
  assert sorted(p.points[-1, 2] for p in paths) == [-9, 9]


def test_sealed_and_exterior_starts():
  assert find_tunnels(shell(), [0, 0, 0]) == []
  assert find_tunnels(shell(), [100, 0, 0]) == []
  assert find_tunnels(shell(open_top=True), [0, 0, 0], probe_radius=2.4) == []


@pytest.mark.parametrize("start", [[0, 0], [0, 0, np.nan], [6, 0, 0]])
def test_bad_start(start):
  with pytest.raises(ValueError):
    find_tunnels(shell(), start)


def test_segment_interior_collision():
  from neurosnap.structure.pockets import _segment_radii

  # Both endpoints fit a 1 Å sphere, but its midpoint collides.
  points = np.array([[-1, 2.6, 0], [1, 2.6, 0]])
  widths = _segment_radii(points, np.zeros((1, 3)), np.array([1.7]))
  np.testing.assert_allclose(widths, [0.9])


def test_site_geometry_and_ranking():
  from neurosnap.io.pdb import parse_pdb

  model = parse_pdb("tests/files/1BTL.pdb", return_type="ensemble")[1]
  regions = find_pockets(model)
  sites = find_pockets(model, ranking="sites")
  assert len(sites) > 1
  assert [p.score for p in sites] == sorted((p.score for p in sites), reverse=True)
  assert all(p.score == p.volume for p in regions)
  source = {tuple(point) for r in regions for point in r.points}
  for site in sites:
    assert site.volume == len(site.points) >= 20
    assert site.score > 0
    np.testing.assert_allclose(site.center, site.points.mean(axis=0))
    for point in site.points:
      source.remove(tuple(point))


def test_start_refinement():
  model = shell(open_top=True)
  start = np.array([2.5, 0, 0])
  fixed = find_tunnels(model, start, max_tunnels=1)[0]
  path = find_tunnels(model, start, max_tunnels=1, start_radius=3)[0]
  np.testing.assert_allclose(fixed.points[0], start)
  assert 0 < np.linalg.norm(path.points[0] - start) <= 3
  assert path.bottleneck_radius > fixed.bottleneck_radius
  assert not find_tunnels(shell(), start, start_radius=3)


def test_shortcuts_preserve_clearance():
  from neurosnap.structure.pockets import _straighten, _segment_radii

  points = np.array([[-3, 0, 0], [0, 4, 0], [3, 0, 0]], dtype=float)
  for y, expected in [(0, 3), (8, 2)]:
    coords = np.array([[0, y, 0]])
    radii = np.array([1.0])
    widths = _segment_radii(points, coords, radii)
    path, result = _straighten(points, widths, coords, radii)
    assert len(path) == expected
    assert result.min() >= widths.min()
    np.testing.assert_allclose(_segment_radii(path, coords, radii), result)


def test_invalid_refinement():
  with pytest.raises(ValueError, match="ranking"):
    find_pockets(shell(), ranking="invalid")
  for radius in (-1, np.nan, np.inf):
    with pytest.raises(ValueError, match="start_radius"):
      find_tunnels(shell(), [0, 0, 0], start_radius=radius)


def test_learned_rank_preserves_candidates():
  from neurosnap.io.pdb import parse_pdb

  model = parse_pdb("tests/files/1BTL.pdb", return_type="ensemble")[1]
  sites = find_pockets(model, ranking="sites")
  ranked = find_pockets(model, ranking="learned")
  assert {tuple(p.center) for p in ranked} == {tuple(p.center) for p in sites}
  assert all(np.isfinite(p.score) for p in ranked)
  assert all(a.score >= b.score for a, b in zip(ranked, ranked[1:]))


@pytest.mark.parametrize("spacing", [0.6, 0.75, 1.0])
def test_rotated_channel(spacing):
  from scipy.spatial.transform import Rotation
  from neurosnap.structure.pockets import _atoms, _segment_radii

  model = shell(open_top=True)
  rotation = Rotation.from_rotvec([0.5, 0.32, -0.65])
  coords, radii = _atoms(model, False)
  rotated = rotation.apply(coords)
  model.atoms = np.array(list(map(tuple, rotated)), dtype=model.atoms.dtype)
  paths = find_tunnels(model, [0, 0, 0], spacing=spacing, max_tunnels=1)
  assert paths
  tunnel = paths[0]
  assert rotation.inv().apply(tunnel.points[-1])[2] > 6
  assert tunnel.bottleneck_radius == pytest.approx(2.3, abs=0.65)
  np.testing.assert_allclose(_segment_radii(tunnel.points, rotated, radii), tunnel.segment_radii, atol=1e-5)
