"""Coordinates around an annotated or candidate cleavage site."""

RESIDUES_BEFORE = 13
RESIDUES_AFTER = 2
RESIDUE_POSITIONS = (*range(-RESIDUES_BEFORE, 0), *range(1, RESIDUES_AFTER + 1))


def cleavage_window(sequence, cut_after):
    # The last removed residue is one-based, so cut_after is also the Python slice boundary.
    if cut_after < RESIDUES_BEFORE or cut_after + RESIDUES_AFTER > len(sequence):
        return None
    return sequence[cut_after - RESIDUES_BEFORE:cut_after + RESIDUES_AFTER]
