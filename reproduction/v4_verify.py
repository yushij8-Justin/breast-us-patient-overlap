"""Read-only, independent audit of paired prediction arrays under the frozen SAP.

The caller checks (a, b, y) against the V3 assignment ledger. This module checks
internal consistency and aggregate statistics without returning any subject data.
"""
import hashlib
import json
import math
import re

import numpy as np


_TOL = 1e-10
_DRAWS = 19_999
_FIELDS = {"y", "a", "b", "p0", "p1", "pb", "arm_a", "arm_b"}


def _require(condition, message):
    if not condition:
        raise ValueError("V4 independent audit: " + message)


def _auc(prob, y):
    # Direct comparison of every positive-negative pair. Exact ties count half.
    pos = prob[y == 1][:, None]
    neg = prob[y == 0][None, :]
    wins = np.count_nonzero(pos > neg)
    ties = np.count_nonzero(pos == neg)
    return (2 * wins + ties) / (2 * pos.size * neg.size)


def _interval(lib, branch, strata):
    # All four seed components are ASCII from a fixed vocabulary.
    seed_text = json.dumps(["US20261230", lib, "boot", branch], separators=(",", ":"))
    seed = int.from_bytes(hashlib.sha256(seed_text.encode("utf-8")).digest()[:8], "big")
    rng = np.random.default_rng(np.random.PCG64(seed))
    total = sum(map(len, strata))
    sampled = np.zeros(_DRAWS, dtype=np.float64)
    variance = 0.0
    for values in strata:
        n = len(values)
        center = math.fsum(values) / n
        variance += n * math.fsum((item - center) ** 2 for item in values) / (n - 1)
        draws = rng.integers(0, n, size=(_DRAWS, n), dtype=np.int64)
        sampled += np.take(values, draws).sum(axis=1)
        del draws
    sampled.sort()

    def quantile(fraction):
        left, rem = divmod((_DRAWS - 1) * fraction, 1000)
        return ((1000 - rem) * sampled[left] + rem * sampled[left + 1]) / (1000 * total)

    return quantile(25), quantile(975), math.sqrt(variance) / total


def verify(lib, branch, root, summary):
    """Reconstruct exposure, check the supplied summary, and raise on disagreement."""
    _require(lib in ("BUS-BRA", "SMC-LUD"), "unrecognized library")
    allowed = {"primary", "strict", "crop", "hog"}
    if lib == "BUS-BRA":
        allowed.update(("old300", "old391"))
    _require(branch in allowed, "unrecognized branch")
    _require((lib, branch) == (summary["lib"], summary["branch"]), "summary identity")
    archive = root / f"{lib}_{branch}.npz"
    _require(archive.is_file() and not archive.is_symlink(), "missing or linked archive")
    with np.load(archive, allow_pickle=False) as source:
        _require(len(source.files) == len(_FIELDS) and set(source.files) == _FIELDS,
                 "archive fields")
        data = {key: source[key] for key in _FIELDS}

    y = data["y"]
    _require(y.ndim == 2 and y.shape[1] == 2, "target shape")
    m = len(y)
    _require(m > 0 and m == summary["pairs"] and 2 * m == summary["cases"], "denominators")
    for key in ("a", "b"):
        token = data[key]
        _require(token.shape == (m,) and token.dtype == np.dtype("U64"), "token schema")
        _require(all(re.fullmatch("[a-f0-9]{64}", x) for x in token), "token encoding")
    _require(len(set(data["a"]) | set(data["b"])) == 2 * m, "repeated case")
    for key in _FIELDS - {"a", "b"}:
        x = data[key]
        _require(x.dtype == np.dtype("float64") and x.shape == (m, 2), "numeric schema " + key)
        _require(np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1, "invalid " + key)
    _require(((y == 0) | (y == 1)).all() and np.array_equal(y[:, 0], y[:, 1]),
             "binary within-pair labels")
    _require((np.diff(y[:, 0]) >= 0).all(), "stratum order")
    zero = int(np.count_nonzero(y[:, 0] == 0))
    _require(0 < zero < m, "both classes required")
    eligible = m >= 100 and min(zero, m - zero) >= 30
    _require(eligible or (lib, branch) != ("BUS-BRA", "primary"), "primary size gate")

    # The donor's own test image is the exposed column in each raw model.
    model_a, model_b = data["arm_a"], data["arm_b"]
    unseen = np.column_stack([model_b[:, 0], model_a[:, 1]])
    seen = np.column_stack([model_a[:, 0], model_b[:, 1]])
    _require(np.array_equal(unseen, data["p0"]) and np.array_equal(seen, data["p1"]),
             "exposure reconstruction")

    def brier(x):
        return math.fsum((float(p) - float(t)) ** 2 for p, t in zip(x.flat, y.flat)) / (2 * m)

    metrics = dict(brier0=brier(unseen), brier1=brier(seen), brier_bg=brier(data["pb"]),
                   auc0=_auc(unseen, y), auc1=_auc(seen, y), auc_bg=_auc(data["pb"], y))
    metrics["auc_diff"] = metrics["auc1"] - metrics["auc0"]
    # Difference of squares via a product, independent of per-arm loss subtraction.
    d = (unseen - seen) * (unseen + seen - 2 * y)
    z = (d[:, 0] + d[:, 1]) * 0.5
    strata = (z[:zero], z[zero:])
    delta = math.fsum(d.flat) / (2 * m)
    weighted = math.fsum((len(s) / m) * (math.fsum(s) / len(s)) for s in strata)
    for value in (math.fsum(z) / m, weighted, metrics["brier0"] - metrics["brier1"]):
        _require(abs(delta - value) <= _TOL, "Brier identity")
    _require(-metrics["brier1"] - _TOL <= delta <= metrics["brier0"] + _TOL, "delta bounds")
    metrics["delta"] = delta
    if eligible:
        metrics["lo"], metrics["hi"], metrics["se"] = _interval(lib, branch, strata)
    else:
        _require(all(summary[k] in (None, "") for k in ("lo", "hi", "se")),
                 "interval on descriptive branch")
    errors = {}
    for key, value in metrics.items():
        error = abs(float(summary[key]) - float(value))
        _require(math.isfinite(error) and error <= _TOL, "summary mismatch " + key)
        errors[key] = error
    return dict(lib=lib, branch=branch, pairs=m, cases=2 * m, verified=True,
                metrics_checked=len(errors), max_abs_diff=max(errors.values()),
                bootstrap_draws=_DRAWS if eligible else 0)
