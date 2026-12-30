"""Read only specified metadata fields, construct labels, and select images.

Original keys and source paths stay in process memory. Derived CSV keys are
reproducible pseudonyms that remain linkable to the source archives.
"""
import csv
import hashlib
import io
import json
import os
import re
import sys
import traceback
import unicodedata
import zipfile
from collections import defaultdict
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run without optimization to enable all validation checks.")

os.umask(0o077)
BUS, LIV = "BUS-BRA", "SMC-LUD"
FILES = {BUS: Path(os.environ["BUS_PATH"]), LIV: Path(os.environ["LIV_PATH"])}
LABELS = {BUS: ["benign", "malignant"], LIV: ["Hemangioma", "HCC"]}
# Input archives as distributed by Zenodo (BUS-BRA 1.0) and Figshare (SMC-LUD v3).
ARCHIVES = {
    BUS: (133917740, "ba3e6ed19cc37c682d8d39e25435bbf8a555a12cb7e641b5f2117685c95580ff"),
    LIV: (1328048074, "754b629f2b98e22b4b8466ec01831a932183ca836de4bc377daee9aa678f9d70"),
}


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def sha(p):
    with Path(p).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bytes_sha(data):
    return hashlib.sha256(data).hexdigest()


def canon(x):
    return unicodedata.normalize("NFC", str(x))


def H(*args):
    fields = [canon(i) for i in ("US20261230", *args)]
    return bytes_sha(json.dumps(fields, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def token(lib, key):
    return H(lib, "caseToken", key)


def name_token(lib, path):
    return H(lib, "imageToken", path)


def preflight():
    for lib, path in FILES.items():
        size, digest = ARCHIVES[lib]
        if not path.is_file() or path.stat().st_size != size or sha(path) != digest:
            print(f"{lib}: verify the source version and ZIP checksum.", file=sys.stderr)
            raise ValueError("source archive mismatch")
        with zipfile.ZipFile(path) as archive:
            assert archive.testzip() is None


def table(z, path, fields):
    """The input fields are an allowlist. No original record is printed."""
    with io.TextIOWrapper(z.open(path), encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        assert len(reader.fieldnames) == len(set(reader.fieldnames))
        assert set(fields) <= set(reader.fieldnames)
        data = [{c: row[c] for c in fields} for row in reader]
    assert all(row[c].strip() for c in fields for row in data)
    summary = {c: dict(missing=0, distinct=len({row[c] for row in data})) for c in fields}
    return data, dict(rows=len(data), selected=summary, discarded_columns=len(reader.fieldnames)-len(fields))


def liverkey(x):
    match = re.search(r"(\d+)$", x.strip())
    assert match is not None
    return str(int(match.group(1)))


def source(lib, z):
    """BUS-BRA groups by Case. In SMC-LUD a linked directory is a case proxy."""
    assert lib in FILES
    paths = z.namelist()
    assert len(paths) == len(set(map(canon, paths)))
    assert all("\\" not in n and ".." not in n.split("/") and not n.startswith("/") for n in paths)
    groups, unmatched = defaultdict(list), defaultdict(list)
    labels, tables = {}, {}
    if lib == BUS:
        rows, tables["metadata"] = table(z, "BUSBRA/bus_data.csv", ["Case", "ID", "Pathology", "BIRADS"])
        for row in rows:
            key = row["Case"].strip()
            y = LABELS[lib].index(row["Pathology"].strip())
            assert key and key == canon(key) and y == labels.setdefault(key, y)
            groups[key].append("BUSBRA/Images/" + row["ID"] + ".png")
        assert len({r["Case"] for r in rows}) == len(groups)
        expected = [p for p in paths if p.startswith("BUSBRA/Images/") and p.endswith(".png")]
        assert sorted(n for g in groups.values() for n in g) == sorted(expected)
        assert max(map(len, groups.values())) == 2
    else:
        rows = None
        for y, diag in enumerate(LABELS[lib]):
            tabs = [n for n in paths if "/" + diag + "/" in n and n.endswith(".csv")]
            assert len(tabs) == 1
            tab, tables[diag] = table(z, tabs[0], ["Subject_id"])
            ids = {liverkey(row["Subject_id"]) for row in tab}
            assert len(ids) == len(tab)
            folders = {}
            for n in paths:
                if not (n.startswith("original_data/" + diag + "/") and "wo caliper" in n
                        and n.lower().endswith((".png", ".jpg"))):
                    continue
                folder = n.split("/")[3]
                nr = liverkey(folder)
                assert folders.setdefault(nr, folder) == folder
                key = diag + "|" + nr
                if nr not in ids:
                    unmatched[key].append(n)
                else:
                    groups[key].append(n)
                    assert labels.setdefault(key, y) == y
            tables[diag]["table_keys_outside_clean"] = len(ids - set(folders))
        assert len(unmatched) == 1 and sum(map(len, unmatched.values())) == 5

    assert len({token(lib, k) for k in groups}) == len(groups)
    selected = [n for g in groups.values() for n in g]
    assert len({name_token(lib, n) for n in selected}) == len(selected)
    stats = {}
    for y, diag in enumerate(LABELS[lib]):
        sizes = [len(v) for k, v in groups.items() if labels[k] == y]
        single = sizes.count(1)
        stats[diag] = dict(files=sum(sizes), keys=len(sizes), single=single, two_plus=len(sizes)-single)
    profile = dict(tables=tables, linked=stats, unlinked_cases=len(unmatched),
                   unlinked_images=sum(map(len, unmatched.values())),
                   unlinked_by_class={x: sum(k.startswith(x + "|") for k in unmatched) for x in LABELS[lib]})
    return dict(groups), labels, rows, profile


def ordering(lib, key, images):
    return sorted(images, key=lambda n: (H(lib, "image", key, n), canon(n).encode("utf-8")))


def valid(im):
    return (im.mode in ("L", "RGB", "P") and "transparency" not in im.info
            and getattr(im, "n_frames", 1) == 1 and min(im.size) > 0)


def safe_run(function):
    """Limit error reporting to the exception class and code locations."""
    try:
        function()
    except Exception as ex:
        locations = [(Path(f.filename).name, f.lineno) for f in traceback.extract_tb(ex.__traceback__)]
        print("STOP", type(ex).__name__, locations, file=sys.stderr)
        raise SystemExit(1) from None
