"""Evals that show whether the harness measures and decides what it claims to.

Eval 1 (here): do the taste scores measure what we think? Items held out from the audience's
own feed should score as more familiar than off-topic items. The eval plan in docs/research.md
("Proposed eval plan") is marked there as a proposal, not taken from a single paper; holding
data out of what the scorer is built from follows the advice to use held-out tasks and keep
evaluation separate (harness survey, https://arxiv.org/pdf/2610.40191). Familiarity itself is
mean top-k cosine to the feed (Montoya et al. 2017; Mrkva & Van Boven, see harness/taste.py).
"""
from __future__ import annotations

import numpy as np

from harness.taste import familiarity, holdout_split


def eval1_separation(N: np.ndarray, far: np.ndarray, holdout: float = 0.2, seed: int = 0) -> dict:
    """Held-out feed items vs off-topic items, both scored for familiarity against the rest of
    the feed (same split as calibrate_band with the same holdout and seed).

    "passed" only checks the ordering. design.md asks for a "clear separation" and sets no
    margin, so the gap is reported for a person to read.
    """
    N_train, held = holdout_split(N, holdout, seed)
    held_fam = float(np.mean([familiarity(x, N_train) for x in held]))
    far_fam = float(np.mean([familiarity(x, N_train) for x in np.atleast_2d(far)]))
    return {"heldout_fam_mean": held_fam, "far_fam_mean": far_fam,
            "gap": held_fam - far_fam, "passed": held_fam > far_fam}
