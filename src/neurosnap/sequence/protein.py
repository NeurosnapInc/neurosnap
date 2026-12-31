import re
from collections import Counter
from typing import Dict

from neurosnap.constants.sequence import (
  AA_MASS_FREE,
  AA_MASS_PROTEIN_AVG,
  AA_MASS_PROTEIN_MONO,
  AA_RECORDS_AMBIGUOUS,
  AA_RECORDS_CANONICAL,
  DEFAULT_PKA,
  STANDARD_AAs,
)


def sanitize_aa_seq(seq: str, *, non_standard: str = "reject", trim_term: bool = True, uppercase=True, clean_whitespace: bool = True) -> str:
  """
  Validates and sanitizes an amino acid sequence string.

  Parameters:
      seq: The input amino acid sequence.
      non_standard: How to handle non-standard amino acids.
          Must be one of:
          - "reject": Raise an error if any non-standard residue is found (default).
          - "convert": Replace non-standard residues with standard equivalents, if possible.
          - "allow": Keep non-standard residues unchanged.
      trim_term: If True, trims terminal stop codons ("*") from the end of the sequence. Default is True.
      uppercase: If True, converts the sequence to uppercase before processing. Default is True.
      clean_whitespace: If True, removes all whitespace characters from the sequence. Default is True.

  Returns:
      The sanitized amino acid sequence.

  Raises:
      ValueError: If an invalid residue is found and `non_standard` is set to "reject",
                  or if a residue cannot be converted when `non_standard` is "convert".
      AssertionError: If `non_standard` is not one of "allow", "convert", or "reject".
  """
  assert non_standard in ("allow", "convert", "reject"), f'Unknown value of "{non_standard}" supplied for non_standard parameter.'

  if uppercase:
    seq = seq.upper()

  if clean_whitespace:
    seq = re.sub(r"\s", "", seq)

  if trim_term:
    seq = seq.rstrip("*")

  new_seq = ""
  for i, x in enumerate(seq, start=1):
    if x not in STANDARD_AAs:
      if non_standard == "allow":
        pass
      elif non_standard == "convert":
        record = AA_RECORDS_AMBIGUOUS.get_by_code(x)
        canonical_record = None if record is None else AA_RECORDS_CANONICAL.get_canonical_record(record)
        if canonical_record is None or canonical_record.code is None:
          raise ValueError(f'Invalid amino acid "{x}" specified at position {i}.')
        x = canonical_record.code
      else:
        raise ValueError(f'Invalid amino acid "{x}" specified at position {i}.')
    new_seq += x
  return new_seq


def aliphatic_index(sequence: str) -> float:
  """Calculate the Ikai aliphatic index of a protein sequence.

  The index is the mole percentage of alanine plus 2.9 times the
  percentage of valine and 3.9 times the combined percentage of
  isoleucine and leucine. All canonical residues contribute to the
  sequence length.

  Args:
    sequence: Protein sequence with the 20 standard one-letter amino acids.
      Letter case and whitespace are ignored.

  Returns:
    The dimensionless aliphatic index.

  Raises:
    ValueError: If the sequence is empty or contains a nonstandard residue.
  """
  sequence = sanitize_aa_seq(sequence, trim_term=False)
  if not sequence:
    raise ValueError("Protein sequence must contain at least one amino acid.")
  counts = Counter(sequence)
  return 100.0 * (counts["A"] + 2.9 * counts["V"] + 3.9 * (counts["I"] + counts["L"])) / len(sequence)


def molecular_weight(sequence: str, aa_mws: Dict[str, float] = AA_MASS_PROTEIN_AVG) -> float:
  """
  Calculate the molecular weight of a protein or peptide sequence.

  This function computes the molecular weight by summing the residue
  masses for each amino acid in the input sequence. By default, it uses
  average amino acid residue masses (`AA_MASS_PROTEIN_AVG`), but you
  can provide a custom mass dictionary (e.g., monoisotopic or free amino
  acid masses).

  Residue masses already exclude the water (H₂O) lost to each peptide
  bond, so one water is added for the terminal H and OH groups. Free amino
  acid masses still include it, so with `AA_MASS_FREE` one water is
  subtracted for each of the (n - 1) peptide bonds instead.

  Args:
      sequence: Amino acid sequence (one-letter codes).
      aa_mws: Dictionary mapping amino acid one-letter codes to molecular
          weights. Defaults to `AA_MASS_PROTEIN_AVG`. Any table other than
          `AA_MASS_FREE` is read as residue masses.

  Returns:
      Estimated molecular weight of the protein or peptide in Daltons (Da).

  Raises:
      ValueError: If the sequence contains an invalid or unsupported
      amino acid code.

  Notes:
      - Use `AA_MASS_PROTEIN_MONO` for monoisotopic mass calculations,
        typically used in mass spectrometry.
      - Use `AA_MASS_PROTEIN_AVG` (default) for average residue masses,
        appropriate for bulk molecular weight estimation.
      - For free amino acids (not incorporated in peptides), use
        `AA_MASS_FREE`.
      - Weight dictionaries are defined in `constants.py`.
  """
  # Remove whitespace and convert to uppercase
  sequence = sequence.strip().upper()

  # Sum molecular weights
  weight = 0.0
  for aa in sequence:
    if aa not in aa_mws:
      raise ValueError(f"Invalid amino acid: {aa}")
    weight += aa_mws[aa]

  if not sequence:
    return weight

  # Average mass of H2O, or its monoisotopic mass to match the monoisotopic table
  water = 18.010565 if aa_mws == AA_MASS_PROTEIN_MONO else 18.015
  if aa_mws == AA_MASS_FREE:
    # Each peptide bond loses one H2O
    weight -= (len(sequence) - 1) * water
  else:
    # Residue masses leave out the H and OH at the two ends of the chain
    weight += water

  return weight


def _fraction_protonated_basic(pH: float, pKa: float) -> float:
  """For BH+ <-> B + H+, returns fraction in the protonated (+1) form."""
  return 1.0 / (1.0 + 10.0 ** (pH - pKa))


def _fraction_deprotonated_acidic(pH: float, pKa: float) -> float:
  """For HA <-> A- + H+, returns fraction in the deprotonated (-1) form."""
  return 1.0 / (1.0 + 10.0 ** (pKa - pH))


def net_charge(sequence: str, pH: float, pKa: Dict[str, float] = DEFAULT_PKA) -> float:
  """
  Calculate the net charge of a protein or peptide sequence at a given pH.

  This function applies the Henderson–Hasselbalch equation to estimate
  the protonation state of titratable groups (N-terminus, C-terminus,
  and ionizable side chains) and computes the overall net charge.

  Args:
      sequence: Amino acid sequence in one-letter codes. Supports the 20
          canonical residues and optionally 'U' (selenocysteine).
          Non-ionizable residues are ignored.
      pH: The solution pH at which to evaluate the net charge.
      pKa: Dictionary of pKa values for titratable groups. Must include
          keys "N_TERMINUS", "C_TERMINUS", "D", "E", "C", "Y",
          "H", "K", and "R". If 'U' is present in the sequence, it
          should also include "U".

  Returns:
      Estimated net charge of the sequence at the given pH.

  Notes:
      Positive charges come from protonated groups:
      - N-terminus
      - Lysine (K)
      - Arginine (R)
      - Histidine (H)

      Negative charges come from deprotonated groups:
      - C-terminus
      - Aspartic acid (D)
      - Glutamic acid (E)
      - Cysteine (C)
      - Tyrosine (Y)
      - Selenocysteine (U), if included

      The calculation assumes independent ionization equilibria and does
      not account for local environment or structural effects. It is best
      interpreted as an approximate charge profile.
  """
  seq = sequence.strip().upper()
  if not seq:
    return 0.0

  counts = Counter(seq)

  # N-terminus (+1 when protonated)
  nterm = _fraction_protonated_basic(pH, pKa["N_TERMINUS"])

  # C-terminus (-1 when deprotonated)
  cterm = _fraction_deprotonated_acidic(pH, pKa["C_TERMINUS"])

  # Side chains
  pos = (
    counts.get("K", 0) * _fraction_protonated_basic(pH, pKa["K"])
    + counts.get("R", 0) * _fraction_protonated_basic(pH, pKa["R"])
    + counts.get("H", 0) * _fraction_protonated_basic(pH, pKa["H"])
  )

  neg = (
    counts.get("D", 0) * _fraction_deprotonated_acidic(pH, pKa["D"])
    + counts.get("E", 0) * _fraction_deprotonated_acidic(pH, pKa["E"])
    + counts.get("C", 0) * _fraction_deprotonated_acidic(pH, pKa["C"])
    + counts.get("Y", 0) * _fraction_deprotonated_acidic(pH, pKa["Y"])
    + counts.get("U", 0) * _fraction_deprotonated_acidic(pH, pKa["U"])  # optional
  )
  return (nterm + pos) - (cterm + neg)


def isoelectric_point(
  sequence: str, pKa: Dict[str, float] = DEFAULT_PKA, *, pH_low: float = 0.0, pH_high: float = 14.0, tol: float = 1e-4, max_iter: int = 100
) -> float:
  """
  Estimate the isoelectric point (pI) of a protein or peptide.

  The pI is the pH at which the net charge of the molecule is zero.
  This function computes the net charge across pH and uses a bisection
  search to find the root.

  Args:
      sequence: Amino acid sequence (one-letter codes). Supports the 20
          canonical residues and optionally 'U' (selenocysteine).
          Non-titratable residues contribute no charge.
      pKa: Dictionary of pKa values for titratable groups. Must include
          keys "N_TERMINUS", "C_TERMINUS", and for side chains
          "D", "E", "C", "Y", "H", "K", "R". If 'U' appears in the
          sequence, include "U" (default ~5.2, approximate).
      pH_low: Lower bound of the bracketing interval for the bisection
          search (default 0.0).
      pH_high: Upper bound of the bracketing interval for the bisection
          search (default 14.0).
      tol: Target absolute net charge tolerance at the solution
          (default 1e-4).
      max_iter: Maximum iterations for the bisection search (default 100).

  Returns:
      Estimated pI.

  Notes:
      - Results depend on the chosen pKa set. For consistency with common
        tools, you may substitute a different pKa dictionary
        (e.g., Bjellqvist or IPC sets).
      - Pyrrolysine ('O') is not included by default due to scarce
        consensus pKa data; it is treated as non-titratable here.
        You can add an entry if you have a value.
      - This model ignores sequence-context and microenvironment effects
        (local shifts in pKa due to neighbors or structure). It’s a good
        heuristic, not a guarantee.
  """
  seq = sequence.strip().upper()
  if not seq:
    return 0.0

  # Validate sequence characters
  valid = STANDARD_AAs | {"U", "O"}
  for aa in seq:
    if aa not in valid:
      raise ValueError(f"Invalid amino acid: {aa}")

  # Bisection search
  lo, hi = pH_low, pH_high
  q_lo = net_charge(seq, lo, pKa)
  q_hi = net_charge(seq, hi, pKa)

  # If the bracket doesn't change sign, still proceed but clamp toward the side
  # where |charge| is smaller to avoid errors on unusual sequences.
  if q_lo == 0:
    return lo
  if q_hi == 0:
    return hi
  if q_lo * q_hi > 0:
    # No sign change; do a guarded search by nudging bounds inward.
    # This keeps the function robust for edge cases (e.g., extremely acidic/basic sequences).
    for _ in range(20):
      mid = (lo + hi) / 2.0
      q_mid = net_charge(seq, mid, pKa)
      if abs(q_mid) < abs(q_lo) and abs(q_mid) < abs(q_hi):
        # Use the best we have if we can't bracket
        best = mid
      lo += 0.1
      hi -= 0.1
    return best if "best" in locals() else (lo + hi) / 2.0

  for _ in range(max_iter):
    mid = (lo + hi) / 2.0
    q_mid = net_charge(seq, mid, pKa)

    if abs(q_mid) <= tol:
      return mid
    # Decide which subinterval keeps the sign change
    if q_lo * q_mid < 0:
      hi, q_hi = mid, q_mid
    else:
      lo, q_lo = mid, q_mid

  # Fallback if not converged within max_iter
  return (lo + hi) / 2.0
