"""Independent pairing check, in memory only. No study files, logs or model calls.

The caller prepares hashes, labels and branch eligibility.
The audit recomputes assignments from those inputs, never from saved role fields.
"""
from hashlib import sha256
from itertools import combinations
from json import dumps
from unicodedata import normalize


def _require(condition, stage):
    if not condition:
        raise ValueError("Independent audit failed at " + stage)


def _order(*parts):
    strings = [normalize("NFC", str(s)) for s in ("US20261230", *parts)]
    payload = dumps(strings, ensure_ascii=False, separators=(",", ":"))
    # Raw digest bytes and lowercase hexadecimal strings sort in the same order.
    return sha256(payload.encode("utf-8")).digest(), strings[-1].encode("utf-8")


def _alarm(a, b, branch):
    if a["raw"] == b["raw"] or a["rgb"] == b["rgb"] or a["inp"] == b["inp"]:
        return True
    distance = (a["dh"] ^ b["dh"]).bit_count()
    if branch == "strict":
        return distance <= 8 or (a["ph"] ^ b["ph"]).bit_count() <= 6
    if branch == "crop" and (a["crop"] == b["crop"] or (a["cdh"] ^ b["cdh"]).bit_count() <= 4):
        return True
    return distance <= 4


def _crosscheck(selected, records, bg, pairs, labels, branch, reverse):
    """Count actual train-image × test-image comparisons, including repeated B."""
    training_base = [selected[key][0] for key in bg]
    evaluation = {key for _, first, second in pairs for key in (first, second)}
    _require(len(evaluation) == 2 * len(pairs) and evaluation.isdisjoint(bg), "case roles")
    test_index = int(reverse)
    checks = 0
    for label, first, second in pairs:
        _require(labels[first] == labels[second] == label, "label balance")
        tests = [selected[key][test_index] for key in (first, second)]
        donors = [selected[key][1 - test_index] for key in (first, second)]
        arms = [training_base + [image] for image in donors]
        _require(len(set(tests + donors)) == 4, "distinct images")
        _require(arms[0][:-1] == arms[1][:-1], "common training pool")
        _require(set(arms[0]) ^ set(arms[1]) == set(donors), "single replacement")
        for donor, train in zip((first, second), arms):
            _require(evaluation.intersection([*bg, donor]) == {donor}, "donor overlap")
            _require(len(train) == len(set(train)) == len(bg) + 1, "training size")
            _require(set(train).isdisjoint(tests), "test isolation")
            for test in tests:
                for image in train:
                    _require(not _alarm(records[test], records[image], branch), "image overlap")
                    checks += 1
    _require(checks == 4 * len(pairs) * (len(bg) + 1), "complete crossing")
    return checks


def _audit(lib, branch, images, records, bg, pairs, labels):
    _require(lib in ("BUS-BRA", "SMC-LUD"), "library")
    _require(branch in ("primary", "old300", "old391", "strict", "crop", "hog"), "branch")
    _require(lib == "BUS-BRA" or branch not in ("old300", "old391"), "exclusion branch")
    _require(len({normalize("NFC", key) for key in images}) == len(images), "unique keys")
    selected, owner, names = {}, {}, set()
    for key, paths in images.items():
        _require(bool(paths) and labels[key] in (0, 1), "eligibility")
        _require(lib != "BUS-BRA" or len(paths) <= 2, "breast multiplicity")
        for path in paths:
            canonical = normalize("NFC", path.replace("\\", "/"))
            _require(canonical not in names, "unique image paths")
            names.add(canonical)
        chosen = sorted(paths, key=lambda p: _order(lib, "image", key, p.replace("\\", "/")))[:2]
        selected[key] = chosen
        for path in chosen:
            owner[path] = key
    _require(set(records) == set(owner), "selected image identities")

    # Never remove an endpoint until every unordered edge has been checked.
    excluded = set()
    alarms = internal = within = comparisons = 0
    for a, b in combinations(owner, 2):
        comparisons += 1
        same = owner[a] == owner[b]
        within += int(same)
        if _alarm(records[a], records[b], branch):
            alarms += 1
            internal += int(same)
            excluded.update((owner[a], owner[b]))
    _require(within == sum(len(v) == 2 for v in selected.values()), "within-case coverage")
    remain = set(selected) - excluded
    base = sorted((k for k in remain if len(selected[k]) == 1), key=lambda k: _order(lib, "base", k))
    _require(list(bg) == base, "background order")
    expected = []
    unmatched = 0
    for y in (0, 1):
        pool = [k for k in remain if len(selected[k]) == 2 and labels[k] == y]
        pool.sort(key=lambda k: _order(lib, "pair", 0, k))
        unmatched += len(pool) % 2
        for i in range(1, len(pool), 2):
            expected.append((y, pool[i-1], pool[i]))
    supplied = [tuple(row) for row in pairs]
    _require(supplied == expected, "pair order and membership")
    _require(len(remain) == len(base) + 2 * len(expected) + unmatched, "case accounting")
    forward = _crosscheck(selected, records, base, supplied, labels, branch, False)
    swapped = _crosscheck(selected, records, base, supplied, labels, branch, True) if branch == "primary" else 0
    return dict(candidate_cases=len(images), selected_images=len(owner), image_comparisons=comparisons,
                alarm_edges=alarms, within_case_pairs=within, within_case_clear=within-internal,
                excluded_cases=len(excluded), background_cases=len(base), unmatched_cases=unmatched,
                pairs=len(expected), paired_cases=2*len(expected), train_test_checks=forward,
                swapped_train_test_checks=swapped, residual_alarms=0)


def audit(lib, branch, images, records, bg, pairs, labels):
    """Return aggregate counts only. Any mismatch aborts, without exposing identifiers."""
    try:
        return _audit(lib, branch, images, records, bg, pairs, labels)
    except (KeyError, IndexError, TypeError, AttributeError, UnicodeError, OverflowError):
        raise ValueError("Independent audit failed at input validation") from None
