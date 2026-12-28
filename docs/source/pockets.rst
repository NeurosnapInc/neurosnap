Finding cavities, pockets and tunnels
=====================================

Use a single model to locate empty regions and rank potential binding sites.

.. code-block:: python

   from neurosnap.io.pdb import parse_pdb
   from neurosnap.structure import find_pockets, find_tunnels

   model = parse_pdb("tests/files/1BTL.pdb", return_type="ensemble")[1]
   regions = find_pockets(model, ranking="sites")
   for region in regions[:5]:
       print(region.kind, region.volume, region.center)

   if regions:
       start = regions[0].local_centers(limit=1)[0]
       for path in find_tunnels(model, start, start_radius=3.0):
           print(path.length, path.bottleneck_radius, path.curvature)

The detector ignores hydrogen, deuterium and, by default, all HETATM records.
This leaves ligand sites empty but also removes structural waters and cofactors.
Set ``include_hetero=True`` in both functions to retain heavy atoms from those records.

Each grid point represents the center of a 1.4 Å probe. A **cavity** is a
connected set of free points the probe cannot reach from outside. A **pocket**
is reachable but lies outside the volume swept by an exterior 4 Å probe.
The detector uses face neighbors and discards regions smaller than 20 Å³.
Volumes measure space available to probe centers. The centroid may fall
outside a curved region, so use ``region.points`` for the full geometry.
For an elongated pocket, ``region.local_centers()`` returns up to three
points in dense lobes, at least 6 Å apart. Each is a valid small-probe position.

Choose ``ranking="sites"`` for ligand-site prediction. The default
``ranking="volume"`` preserves whole regions and uses volume as the score.
Site ranking partitions each region around up to eight density peaks.
Each voxel belongs to its nearest peak, and only the connected component
containing that peak is retained. The minimum-volume filter applies again
to the resulting lobes. The site score multiplies the lobe volume within
4 Å of the peak by the number of receptor atoms within 10 Å of it.
Consequently the score rewards both local space and enclosure. Site
volumes need not sum to the original region volume.

For a trained alternative, set ``ranking="learned"``. It uses the same
lobes and assigns a relative score from 23 features, including centroid
depth, compactness, surface-normal variation, enclosure, polar contacts
and hydrophobic residue fraction. Higher scores rank first. Scores are
not probabilities. The model uses only receptor atoms for prediction.
It was fit with a regularized listwise softmax loss on 142 informative
complexes among the 251 Chen11 entries in the
`P2Rank data snapshot <https://github.com/rdk/p2rank-datasets/tree/0236ecb38cbb60b89849a1ea36fbd9ee93f3e906>`_.
Training labels use a 4 Å centroid cutoff for the largest hetero residue
by heavy atom count. Complexes without both positive and negative
candidates contribute no training examples. Refit with
``python scripts/train_pocket_rank.py BASE``, using a fit.ds manifest
of relative PDB paths and corresponding files under BASE/cache.

The default 1 Å pocket grid is a starting point. Try ``spacing=0.75`` to check
whether narrow openings remain connected. Memory grows with the number of
voxels, and the detector rejects grids above 16 million voxels.

Tracing tunnels
---------------

Supply an XYZ position in Å to trace paths to bulk solvent. The default
0.9 Å probe can traverse narrower passages than the pocket detector.
The tunnel grid has 0.75 Å spacing and includes the exact start.
A 3 Å probe defines exterior solvent. A sealed start or a point already
in exterior solvent returns an empty list. If an atom overlaps the starting
probe, the function raises ``ValueError``.

By default the route starts at the supplied point. Set ``start_radius=3.0``
to allow a shift of up to 3 Å when the supplied point is approximate.
The shift must admit the probe along its entire length. Among points with
at least the original grid clearance, the heuristic favors clearance and
nearby receptor atoms and penalizes displacement. It scores a point as
clearance in Å plus 0.04 times the number of atoms within 8 Å minus 0.15
times the shift in Å. Clearance is capped at the outer radius.
The first point in the returned path is the adjusted start. Length and
bottleneck measurements exclude the shift. Leave the radius at zero to
measure a route from an exact location.

The search generates 26-neighbor edges on demand. Dijkstra's algorithm
uses step length divided by the smaller endpoint clearance squared.
After reaching solvent the search explores a limited additional cost
range. It excludes neighborhoods of previously detected mouths, then
performs a second search on the same clearance field with a fourfold
traversal penalty on previous paths. Exit spacing varies with displacement.
Similar routes are filtered using 12 equal arc-length samples. Up to
12 routes are returned by default. Set ``max_tunnels`` to adjust this cap.
The search limits each pass to 500,000 discovered nodes. If the initial
interior search finds no path, it retries at two-thirds spacing when
memory permits. Use ``adaptive=False`` to disable that retry.

Every segment is checked against atomic spheres. Invalid edges are
blocked and the search restarts. Straight shortcuts must preserve local
clearance. At the narrowest bend the algorithm tries half-step offsets,
local Voronoi vertices and continuous line refinement. Each proposal
must improve the minimum clearance of the two adjacent segments.
Final cost sums segment lengths divided by squared segment clearance,
with clearance capped at the exterior radius. This heuristic search
does not enumerate every possible channel.

``path.points`` contains XYZ coordinates in traversal order.
``path.segment_radii[i]`` gives the minimum clearance from point i to
point i+1 in Å. Curvature is path length divided by end-to-end distance.
All results describe one static conformation.
