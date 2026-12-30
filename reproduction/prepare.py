"""Rebuild the analytic cohorts, duplicate checks, and sensitivity schedules.

Run via the package launcher. Treat the generated private_v3 directory as
potentially linkable data. Nothing is extracted to disk from the ZIP files.
"""
import json
import os
import zipfile
from pathlib import Path

from pixel_audit import pixel_record, image_headers, geometry
from prior_eligibility import prior_sets
from v3_schedule import branch_plan, csv_out
from v3_source import BUS, LIV, FILES, name_token, ordering, preflight, safe_run, sha, source


def prepare(root):
    if not root.is_dir() or root.is_symlink() or os.path.lexists(root / "flow.json"):
        raise ValueError("Choose a fresh, private output directory.")
    preflight()
    out = root / "private_v3"
    out.mkdir(mode=0o700)
    flow = dict(seed_root="US20261230", datasets={})
    for lib, path in FILES.items():
        with zipfile.ZipFile(path) as z:
            groups, labels, rows, profile = source(lib, z)
            report = dict(profile=profile, branches={})
            prior = {}
            if lib == BUS:
                prior, report["prior"] = prior_sets(z, rows, groups, labels)
            del rows
            headers = image_headers(z, groups)
            if lib == LIV:
                report["geometry_linked"] = geometry(groups, labels, headers)
            # Reuse only single-image transforms. Rebuild the eligible set,
            # image selection and graph independently for each branch.
            rec = {n: pixel_record(z.read(n)) for key, paths in groups.items()
                   for n in ordering(lib, key, paths)[:2]}
            fields = ["raw", "rgb", "inp", "dh", "ph", "crop", "cdh"]
            csv_out(out, lib + "_technical", "image_token " + " ".join(fields),
                    ([name_token(lib, n), *(rec[n][f] for f in fields)]
                     for n in sorted(rec, key=lambda p: name_token(lib, p))))
            for branch in ["primary", *prior, "strict", "crop", "hog"]:
                detail = branch_plan(out, lib, branch, groups, labels, prior, rec, headers)
                report["branches"][branch] = detail
                print(lib, branch, "pairs:", [row["pairs"] for row in detail["strata"]],
                      "background:", detail["total"]["background"], "status:", detail["gate"],
                      "residual alarms:", detail["second_implementation"]["residual_alarms"], flush=True)
            for suffix in ["background", "pairs", "cleaning_log", "edges"]:
                assert sha(out / f"{lib}_primary_{suffix}.csv") == sha(out / f"{lib}_hog_{suffix}.csv")
            flow["datasets"][lib] = report
    assert len(list(out.glob("*.csv"))) == 48
    with (root / "flow.json").open("x", encoding="utf-8") as stream:
        json.dump(flow, stream, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    safe_run(lambda: prepare(Path(os.environ["WORK_ROOT"])))
