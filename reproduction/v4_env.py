"""Environment shared by the feature, fitting and summary workers."""
import csv
import os
import random
import sys
from pathlib import Path

from v3_source import sha, read, BUS, LIV, FILES, source, name_token, token, bytes_sha, safe_run
import numpy as np

if not __debug__:
    raise RuntimeError('Assertions must be enabled')
os.umask(0o077)
F = Path(__file__).resolve().parent
R = A = Path(os.environ['WORK_ROOT'])
V = A / 'private_v3'
WEIGHTS = Path(os.environ['WEIGHTS_PATH'])
PYTHON = sys.executable
random.seed(20261230)
np.random.seed(20261230)


def checks(*others):
    for path in (R, V, *others):
        assert path.is_dir() and path.resolve(strict=True) == path
        assert path.is_relative_to(R) and path.stat().st_dev == R.stat().st_dev


def rows(lib, what):
    path = V / (lib + '_' + what + '.csv')
    assert path.is_file() and not path.is_symlink()
    with path.open(encoding='utf8', newline='') as fp:
        return list(csv.DictReader(fp))


def branch_list():
    study = read(A / 'flow.json')['datasets']
    return [(k, b) for k in (BUS, LIV) for b in study[k]['branches']]


def branch_data(lib, b):
    return read(A / 'flow.json')['datasets'][lib]['branches'][b]


def write_json(fn, d):
    import json
    with fn.open('x', encoding='utf-8') as stream:
        json.dump(d, stream, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def unit(lib, b):
    return lib + '_' + b


def task_root(key):
    assert key == 'model'
    root = R / key
    checks(root, *(root / q for q in ('features', 'predictions', 'logs', 'outputs')))
    return root
