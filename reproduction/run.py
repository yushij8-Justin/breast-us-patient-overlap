"""Rebuild the ultrasound overlap experiment from two local releases and local weights."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

if not __debug__:
    raise RuntimeError("Run without -O or PYTHONOPTIMIZE")
os.umask(0o077)
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "expected"
WEIGHT_HASH = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
os.environ.pop("PYTHONPATH", None)
os.environ.update(PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="20261230")
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def compare(directory):
    """Exact check plus a secondary audit of numeric differences in nonidentical files."""
    paths = sorted(REFERENCE.glob("*.csv"))
    assert len(paths) == 12
    assert {p.name for p in paths} == {p.name for p in directory.glob("*.csv")}
    audit = {}
    for path in paths:
        fresh = directory / path.name
        expected = digest(path)
        obtained = digest(fresh)
        with path.open(newline="", encoding="utf8") as a, fresh.open(newline="", encoding="utf8") as b:
            old, new = list(csv.reader(a)), list(csv.reader(b))
        assert old[0] == new[0] and len(old) == len(new), path.name
        delta = 0.0
        for x, y in zip(old[1:], new[1:], strict=True):
            assert len(x) == len(y) == len(old[0])
            for key, ref, result in zip(old[0], x, y, strict=True):
                if ref == result:
                    continue
                if not ('.' in ref or 'e-' in ref):
                    raise ValueError(f"Non-float mismatch in {path.name} column {key}")
                err = abs(float(ref) - float(result))
                if not math.isfinite(err):
                    raise ValueError(f"Invalid number in {path.name} column {key}")
                delta = max(delta, err)
        audit[path.name] = dict(rows=len(new)-1, sha256=obtained, byte_identical=obtained == expected,
                                max_abs_difference=delta)
    return audit


def self_test():
    """A small, data-independent check of the solver and the two bootstrap implementations."""
    import tempfile
    import numpy as np
    import torch
    from solver import logit
    from v4_stats import summarize
    from v4_verify import verify

    torch.set_num_threads(1)
    x = np.array([[-1., 0.], [1., 0.], [0., -1.], [0., 1.]])
    y = np.array([0., 1., 0., 1.])
    p = logit(x, y, x)
    assert p[0] < 0.5 < p[1] and abs(p.sum() - 2) < 1e-10
    assert np.array_equal(p, logit(x, y, x))
    labels = np.repeat(np.arange(2, dtype=np.float64), 50)[:, None].repeat(2, axis=1)
    p0 = np.full_like(labels, 0.5)
    p1 = np.where(labels == 0, 0.2, 0.8)
    summary, _ = summarize("BUS-BRA", "primary", labels, p0, p1, p0)
    assert abs(summary["delta"] - 0.21) < 1e-10
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        np.savez(folder / "BUS-BRA_primary.npz", y=labels, p0=p0, p1=p1, pb=p0,
                 a=np.array([f"{j:064x}" for j in range(100)]),
                 b=np.array([f"{j:064x}" for j in range(100, 200)]),
                 arm_a=np.c_[p1[:, 0], p0[:, 1]], arm_b=np.c_[p0[:, 0], p1[:, 1]])
        assert verify("BUS-BRA", "primary", folder, summary)["verified"]
    print("Synthetic check passed. No source images or reference tables were used.")


def run(args):
    bus, liver, weights = [f.expanduser().resolve(strict=True)
                            for f in (args.bus, args.liver, args.weights)]
    if not all(p.is_file() for p in (bus, liver, weights)):
        raise ValueError("All three inputs must be local files")
    if digest(weights) != WEIGHT_HASH:
        raise ValueError("Unexpected weight file")
    out = args.out.expanduser()
    if os.path.lexists(out):
        raise FileExistsError("Specify a new output directory")
    parent = out.parent.resolve(strict=True)
    if parent.is_relative_to(HERE):
        raise ValueError("Choose an output location outside the code folder")
    if args.r_check and not shutil.which("Rscript"):
        raise RuntimeError("Cannot find Rscript for the requested secondary check")
    root = parent / out.name
    root.mkdir(mode=0o700)
    scratch = root / "tmp"
    scratch.mkdir(mode=0o700)
    os.environ.update(BUS_PATH=str(bus), LIV_PATH=str(liver), WEIGHTS_PATH=str(weights),
                      WORK_ROOT=str(root), TMPDIR=str(scratch), TEMP=str(scratch), TMP=str(scratch),
                      XDG_CACHE_HOME=str(scratch / "cache"), MPLCONFIGDIR=str(scratch / "mpl"),
                      TORCH_HOME=str(scratch / "torch"))
    import tempfile
    tempfile.tempdir = str(scratch)
    subprocess.run([sys.executable, "-B", str(HERE / "prepare.py")], cwd=root, check=True)
    from v4_env import checks, write_json
    from v4_jobs import features, fits
    from v4_collect import collect
    checks(root)
    model = root / "model"
    model.mkdir(mode=0o700)
    for key in ("features", "predictions", "logs", "outputs"):
        (model / key).mkdir(mode=0o700)
    features(model.name)
    fits(model.name)
    collect(model)
    outputs = model / "outputs"
    if args.r_check:
        subprocess.run(["Rscript", "--vanilla", str(HERE / "check_aggregates.R"), str(outputs)],
                       cwd=root, check=True)
    audit = compare(outputs)
    exact = sum(v["byte_identical"] for v in audit.values())
    maximum = max(v["max_abs_difference"] for v in audit.values())
    write_json(root / "audit.json", dict(tables=audit, byte_identical=exact,
                                        max_abs_difference=maximum, r_check=args.r_check))
    print(f"Reference comparison: {exact}/12 files byte-identical. Maximum absolute difference {maximum:g}.")
    if exact != 12:
        raise RuntimeError("Exact replication failed. Review audit.json and platform versions.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("bus", "liver", "weights", "out"):
        p.add_argument("--" + k, type=Path)
    p.add_argument("--r-check", action="store_true", help="Also run the base R cross-check")
    p.add_argument("--self-test", action="store_true", help="Test synthetic data only")
    args = p.parse_args()
    if args.self_test:
        return self_test()
    if not all((args.bus, args.liver, args.weights, args.out)):
        p.error("--bus, --liver, --weights and --out are required for the experiment")
    run(args)


if __name__ == "__main__":
    main()

