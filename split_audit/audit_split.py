"""Count key overlap independently of previously screened image matches for ONE split."""
import argparse
import csv
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

PARTS = ('train', 'validation', 'test')
UNKNOWN = {'', 'na', 'none', 'null', 'n/a', 'unknown', 'nan', 'missing', 'unlinked', '?'}


def rows(path, header):
    with Path(path).open('r', encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != header:
            raise ValueError('Incorrect CSV header')
        for n, row in enumerate(reader, 2):
            if len(row) != len(header) or any(x != x.strip() for x in row):
                raise ValueError(f'Invalid fields or surrounding whitespace on line {n}')
            yield row


def audit(manifest, flags=None, *, key_type='unknown', complete=False):
    if key_type not in ('patient', 'case', 'directory', 'unknown'):
        raise ValueError('Unrecognized key type')
    if complete and flags is None:
        raise ValueError('A complete screen requires an explicit file of flagged pairs')
    units = {}
    part = {}
    for i, k, p in rows(manifest, ['image_key', 'unit_key', 'partition']):
        if i.casefold() in UNKNOWN or i in part or p not in PARTS:
            raise ValueError('Unknown or repeated image key, or invalid partition')
        units[i] = None if k.casefold() in UNKNOWN else k
        part[i] = p
    if not {'train', 'test'} <= set(part.values()):
        raise ValueError('One nonempty training set and one nonempty test set are required')
    seen = set()
    if flags is not None:
        for i, j in rows(flags, ['image_a', 'image_b']):
            if i == j or i not in part or j not in part or part[i] == part[j]:
                raise ValueError('Expected two distinct images in different partitions of this split')
            seen.add(tuple(sorted([i, j])))
    sets = {p: {i for i in part if part[i] == p} for p in PARTS if p in part.values()}
    keys = {p: {units[i] for i in ids if units[i] is not None} for p, ids in sets.items()}
    report = {'unit_key_type': key_type, 'image_screen': 'declared_complete' if complete else
              ('partial' if flags is not None else 'not_supplied'), 'partitions': {}, 'comparisons': {}}
    for p, ids in sets.items():
        report['partitions'][p] = dict(images=len(ids), known_keys=len(keys[p]),
                                       images_missing_key=sum(units[i] is None for i in ids))
    for left, right in combinations(sets, 2):
        shared = keys[left] & keys[right]
        unknown = sum(report['partitions'][p]['images_missing_key'] for p in (left, right))
        pair_flags = [(a, b) if part[a] == left else (b, a) for a, b in seen
                      if {part[a], part[b]} == {left, right}]
        # A shared key is flagged here only if the two images in a flagged pair share that key.
        same = {units[a] for a, b in pair_flags if units[a] and units[a] == units[b]}
        category = Counter('unknown_key' if None in (units[a], units[b]) else
                           ('same_key' if units[a] == units[b] else 'different_keys')
                           for a, b in pair_flags)
        report['comparisons'][left + '_vs_' + right] = {
            'shared_known_keys': len(shared),
            'right_images_with_key_also_on_left': sum(units[i] in shared for i in sets[right]),
            'observed_flagged_pairs': len(pair_flags) if flags is not None else None,
            'observed_flags_by_key_relation': ({c: category[c] for c in
                ('same_key', 'different_keys', 'unknown_key')} if flags is not None else None),
            'known_keys_in_flagged_pairs': (len({units[i] for pair in pair_flags for i in pair} - {None})
                                            if flags is not None else None),
            'right_images_in_flagged_pairs': len({b for a, b in pair_flags}) if flags is not None else None,
            'shared_keys_without_same_key_flag': len(shared - same) if complete else None,
            'images_with_missing_keys': unknown,
            'identity_limit': ('incomplete_or_proxy_keys' if unknown or key_type != 'patient'
                               else 'relies_on_provided_patient_mapping')
        }
    return report


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('manifest')
    ap.add_argument('--key-type', choices=['patient', 'case', 'directory', 'unknown'], default='unknown')
    ap.add_argument('--flags', help='Cross-partition image pairs already flagged by an external screen')
    ap.add_argument('--screen-complete', action='store_true',
                    help='Assert that all cross-partition pairs were screened and all flags supplied')
    args = ap.parse_args()
    try:
        result = audit(args.manifest, args.flags, key_type=args.key_type, complete=args.screen_complete)
    except (OSError, UnicodeError, csv.Error, ValueError) as exc:
        ap.error(str(exc) if type(exc) is ValueError else 'Unreadable local CSV')
    print(json.dumps(result, indent=2, sort_keys=True))
