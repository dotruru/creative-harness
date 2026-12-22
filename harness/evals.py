"""Evals that show whether the scores measure what they claim to.

Eval 1 (here): do the taste scores measure what we think? Items held out from the audience's
own feed should score as more familiar, and less novel, than off-topic items. This eval is this
project's proposal, not taken from a single paper. It is a sanity check that the embedding
separates on-topic from off-topic items, not evidence that the scores track what people find
familiar (docs/framework.md, "Definitions"). Keeping the evaluation separate from what is being evaluated is in the spirit of the
harness survey's advice to separate internal critics from external evaluators
(https://arxiv.org/pdf/2610.40191); that advice is about evaluation, and the hold-out split
here is this project's choice.

The idea that familiarity is measured against what the audience sees now comes from Montoya et
al. 2017 and Mrkva & Van Boven (see harness/taste.py). The formula, mean cosine to the k = 5
nearest feed items, is this project's proposal.
"""
from __future__ import annotations

import numpy as np

from harness.taste import check_calibration_sets, familiarity, holdout_split, novelty


def _auc(better: np.ndarray, worse: np.ndarray) -> float:
    """Share of (better, worse) pairs where better > worse; ties count 0.5."""
    b, w = better[:, None], worse[None, :]
    return float(np.mean((b > w) + 0.5 * (b == w)))


def eval1_separation(N: np.ndarray, far: np.ndarray, holdout: float = 0.2, seed: int = 0) -> dict:
    """Held-out feed items vs off-topic items, both scored against the rest of the feed (same
    split as calibrate_band with the same holdout and seed).

    Returns means, gap (held - far familiarity), auc_fam (share of (held, far) pairs where the
    held item is more familiar), the same for novelty in the opposite direction (auc_nov: held
    item less novel), and n_held / n_far, so the result can be read against its sample size.

    "passed" (held familiarity mean > far) and "nov_passed" (held novelty mean < far) only check
    the ordering and have no margin: no threshold for a "clear separation" has been set,
    so the gap and AUCs are for a person to read.

    ValueError if far shares any row with N: a far item that is also in N_train matches itself
    and inflates far familiarity, which makes the eval meaningless.
    """
    N, far = check_calibration_sets(N, far)
    shared = {tuple(r) for r in N} & {tuple(r) for r in far}
    if shared:
        raise ValueError(f"far set shares {len(shared)} rows with the feed; Eval 1 needs disjoint sets")
    N_train, held = holdout_split(N, holdout, seed)
    hf = np.array([familiarity(x, N_train) for x in held])
    ff = np.array([familiarity(x, N_train) for x in far])
    hn = np.array([novelty(x, N_train) for x in held])
    fn = np.array([novelty(x, N_train) for x in far])
    return {
        "heldout_fam_mean": float(hf.mean()), "far_fam_mean": float(ff.mean()),
        "gap": float(hf.mean() - ff.mean()), "auc_fam": _auc(hf, ff),
        "heldout_nov_mean": float(hn.mean()), "far_nov_mean": float(fn.mean()),
        "auc_nov": _auc(-hn, -fn),
        "n_held": len(held), "n_far": len(far),
        "passed": bool(hf.mean() > ff.mean()), "nov_passed": bool(hn.mean() < fn.mean()),
    }
