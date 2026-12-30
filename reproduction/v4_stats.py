"""In-memory estimates for the prespecified analysis.

The caller verifies the V3 role order, background size and branch eligibility.
Rows are intact pairs in that order. The two columns are the two cases.
All returned numbers are unrounded native Python values. No data or file I/O.
"""
from hashlib import sha256
import json
import math
from unicodedata import normalize

import numpy as np


_DRAWS = 19_999
_TOL = 1e-10
_LIBS = ("BUS-BRA", "SMC-LUD")
_BRANCHES = ("primary", "strict", "hog", "crop", "old300", "old391")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _auc(y, p):
    """A positive case beats a negative case with full credit, a tie with half."""
    negatives = np.sort(p[y == 0])
    positives = p[y == 1]
    left = np.searchsorted(negatives, positives, side="left")
    right = np.searchsorted(negatives, positives, side="right")
    return float((left + right).sum() / (2 * positives.size * negatives.size))


def _interval(lib, branch, groups):
    # Match the prespecified bootstrap algorithm exactly, including summation order.
    fields = [normalize("NFC", s) for s in ("US20261230", lib, "boot", branch)]
    payload = json.dumps(fields, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    seed = int(sha256(payload).hexdigest()[:16], 16)
    rng = np.random.default_rng(np.random.PCG64(seed))
    total = sum(len(g) for g in groups)
    draws = np.zeros(_DRAWS, dtype=np.float64)
    for g in groups:
        indices = rng.integers(0, len(g), size=(_DRAWS, len(g)), dtype=np.int64)
        draws += g[indices].sum(axis=1) / total
    lo, hi = np.quantile(draws, (0.025, 0.975), method="linear")
    _require(np.isfinite([lo, hi]).all() and lo <= hi, "Invalid bootstrap interval")
    return float(lo), float(hi)


def _describe(lib, branch, loss0, loss1, loss_bg):
    d = loss0 - loss1
    diff = float(d.mean())
    b0, b1 = float(loss0.mean()), float(loss1.mean())
    _require(abs(diff - (b0 - b1)) <= _TOL and -b1 - _TOL <= diff <= b0 + _TOL,
             "Brier identity or bounds failed")
    q1, median, q3 = np.quantile(d, (0.25, 0.5, 0.75), method="linear")
    return dict(
        lib=lib, branch=branch, cases=int(d.size), pairs=len(d),
        brier0=b0, brier1=b1, brier_bg=float(loss_bg.mean()), delta=diff,
        near_floor=b0 <= 0.010,
        d_min=float(d.min()), d_q1=float(q1), d_median=float(median),
        d_q3=float(q3), d_max=float(d.max()),
        d_sd=0.0 if np.ptp(d) == 0 else float(d.std(ddof=1)),
        d_negative=int(np.count_nonzero(d < 0)), d_zero=int(np.count_nonzero(d == 0)),
        d_positive=int(np.count_nonzero(d > 0)),
    )


def summarize(lib, branch, y, p0, p1, pb):
    """Return one pooled row and rows for y=0,1. p0 is unseen, p1 exposed.

    Only the BUS-BRA primary branch gets a directional interpretation.
    A below-threshold auxiliary branch is descriptive, with no interval or SE.
    """
    _require(lib in _LIBS and branch in _BRANCHES, "Unknown library or branch")
    _require(lib == "BUS-BRA" or branch not in ("old300", "old391"), "Invalid branch for library")
    y, p0, p1, pb = map(np.asarray, (y, p0, p1, pb))
    _require(y.ndim == 2 and y.shape[1] == 2, "Expected a two-column label matrix")
    for a in (y, p0, p1, pb):
        _require(a.dtype == np.float64 and a.shape == y.shape and np.isfinite(a).all(),
                 "Expected complete, matching float64 pair matrices")
        _require(((0 <= a) & (a <= 1)).all(), "Probability or label out of range")
    _require(((y == 0) | (y == 1)).all() and (y[:, 0] == y[:, 1]).all(),
             "Expected binary, within-pair concordant labels")
    _require((np.diff(y[:, 0]) >= 0).all(), "Expected class order 0 then 1")
    strata = [y[:, 0] == h for h in (0, 1)]
    counts = [int(mask.sum()) for mask in strata]
    _require(min(counts) >= 1, "No matched pairs in a stratum")
    confirmatory = lib == "BUS-BRA" and branch == "primary"
    enough = len(y) >= 100 and min(counts) >= 30
    _require(not confirmatory or enough, "Primary pair threshold not met")

    losses = [np.square(p - y) for p in (p0, p1, pb)]
    row = _describe(lib, branch, *losses)
    z = (losses[0] - losses[1]).mean(axis=1)
    groups = [z[mask] for mask in strata]
    class_rows = []
    for h, (mask, g) in enumerate(zip(strata, groups)):
        sub = _describe(lib, branch, *(loss[mask] for loss in losses))
        # A constant vector's computed std may be nonzero from roundoff alone.
        constant = bool(np.ptp(g) == 0) if len(g) > 1 else None
        sd = None if len(g) == 1 else (0.0 if constant else float(g.std(ddof=1)))
        sub.update(y=h, z_sd=sd, zero_variance=constant)
        _require(abs(sub["delta"] - g.mean()) <= _TOL, "Stratum mean mismatch")
        class_rows.append(sub)
    weighted = sum((len(g) / len(z)) * float(g.mean()) for g in groups)
    _require(abs(row["delta"] - weighted) <= _TOL and abs(row["delta"] - z.mean()) <= _TOL,
             "Case, matched-pair and weighted estimates disagree")
    auc0, auc1, auc_bg = (_auc(y, p) for p in (p0, p1, pb))
    zero_count = sum(sub["zero_variance"] is True for sub in class_rows)
    row.update(auc0=auc0, auc1=auc1, auc_bg=auc_bg, auc_diff=auc1-auc0,
               confirmatory=confirmatory, zero_variance_strata=zero_count,
               bootstrap_draws=0, lo=None, hi=None, se=None, half_width=None,
               precision_met=None, ci_status="too_few_pairs", direction="not_applicable")
    if enough:
        variance = sum((s["pairs"] / len(z))**2 * s["z_sd"]**2 / s["pairs"] for s in class_rows)
        se = math.sqrt(variance)
        _require(math.isfinite(se), "Non-finite analytical standard error")
        lo, hi = _interval(lib, branch, groups)
        status = "all_strata_constant" if zero_count == 2 else ("degenerate" if hi == lo else "ok")
        half = (hi - lo) / 2
        row.update(bootstrap_draws=_DRAWS, lo=lo, hi=hi, se=se, half_width=half,
                   precision_met=(half <= 0.010) if status == "ok" else None, ci_status=status)
        if confirmatory:
            if status != "ok":
                row["direction"] = "unreliable"
            elif lo > 0:
                row["direction"] = "positive"
            elif hi < 0:
                row["direction"] = "negative"
            else:
                row["direction"] = "indeterminate"
    return row, class_rows


def repeat_summary(lib, kind, values):
    """Summarize completed rounds only. Never silently drop a failed estimate.

    A deliberately skipped series may be passed as an empty iterable.
    """
    _require(lib in _LIBS and isinstance(kind, str) and bool(kind), "Invalid repeat metadata")
    a = np.asarray(list(values), dtype=np.float64)
    _require(a.ndim == 1 and np.isfinite(a).all() and (np.abs(a) <= 1).all(),
             "Missing or invalid repeat estimate")
    row = dict(lib=lib, kind=kind, valid_rounds=len(a),
               median=None, q1=None, q3=None, min=None, max=None)
    if len(a):
        q1, median, q3 = np.quantile(a, (0.25, 0.5, 0.75), method="linear")
        row.update(median=float(median), q1=float(q1), q3=float(q3),
                   min=float(a.min()), max=float(a.max()))
    return row
