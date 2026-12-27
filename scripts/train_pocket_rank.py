"""Fit a linear site ranker from a manifest of independent ligand-bound PDBs."""

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from neurosnap.io.pdb import parse_pdb
from neurosnap.structure import find_pockets
from neurosnap.structure._common import coord_matrix, filter_structure_atoms
from neurosnap.structure._site_rank import features


def examples(path):
  """Use the largest heavy-atom hetero residue as the Chen11 target."""
  models = parse_pdb(path, return_type="ensemble")
  model = models[models.model_ids[0]]
  ann = model.atom_annotations
  heavy = ~np.isin(ann["element"], ["H", "D"])
  groups = {}
  for i in np.flatnonzero(heavy & ann["hetero"]):
    key = tuple(ann[field][i] for field in ("res_name", "chain_id", "res_id", "ins_code"))
    groups.setdefault(key, []).append(i)
  if not groups:
    return None
  target = coord_matrix(model)[max(groups.values(), key=len)].mean(axis=0)
  filter_structure_atoms(model, heavy & ~ann["hetero"])
  sites = find_pockets(model, ranking="sites")
  hits = np.array([np.linalg.norm(r.center - target) <= 4 for r in sites])
  if not hits.any() or hits.all():
    return None
  ann = model.atom_annotations
  return features(sites, coord_matrix(model), ann["element"], ann["res_name"]), hits / hits.sum()


def fit(records):
  """Fit a listwise softmax loss with equal weight for each informative complex."""
  if not records:
    raise ValueError("No complexes have both positive and negative pocket candidates.")
  scale = np.vstack([x for x, y in records]).std(axis=0).clip(min=1e-6)
  scaled = [(x / scale, y) for x, y in records]

  def loss(w):
    value = w @ w
    grad = 2 * w
    for x, y in scaled:
      logits = x @ w
      value += logsumexp(logits) - y @ logits
      grad += x.T @ (softmax(logits) - y)
    return value, grad

  result = minimize(loss, np.zeros_like(scale), jac=True, method="L-BFGS-B")
  if not result.success:
    raise RuntimeError(result.message)
  return result.x / scale


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("base", type=Path)
  args = parser.parse_args()
  with Pool(4) as pool:
    records = pool.map(examples, [args.base / "cache" / n for n in (args.base / "fit.ds").read_text().splitlines()])
  valid = [r for r in records if r is not None]
  print(len(valid), "informative cases")
  print(fit(valid).tolist())
