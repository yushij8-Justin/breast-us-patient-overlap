"""Rebuild prior BI-RADS category 4 eligibility using the public BUS-BRA masks.

Only the prior-exclusion branches use this membership. No prior model, lesion
score or prior case list is required. The classifier never receives a mask.
"""
import io
from collections import defaultdict

import numpy as np
from PIL import Image
from scipy.ndimage import label


def prior_sets(z, rows, groups, labels):
    def eligible(image_id):
        image_name = "BUSBRA/Images/" + image_id + ".png"
        mask_name = "BUSBRA/Masks/" + image_id.replace("bus_", "mask_", 1) + ".png"
        with Image.open(io.BytesIO(z.read(image_name))) as im, Image.open(io.BytesIO(z.read(mask_name))) as mask:
            im.load()
            mask.load()
            if im.size != mask.size:
                return False
            fg = np.asarray(mask.convert("L")) >= 128
            return bool(fg.sum() >= 20
                        and label(fg, structure=np.ones((3, 3), dtype="uint8"))[1] == 1
                        and not any(np.any(v) for v in (fg[0], fg[-1], fg[:, 0], fg[:, -1])))

    by_case = defaultdict(list)
    for row in rows:
        by_case[row["Case"].strip()].append(row)
    first, alternate = set(), set()
    for key, rr in by_case.items():
        if {r["BIRADS"].strip() for r in rr} != {"4"}:
            continue
        ids = sorted(r["ID"] for r in rr)
        if eligible(ids[0]):
            first.add(key)
        if eligible(ids[-1]):
            alternate.add(key)

    union = first | alternate
    two = {k for k in groups if len(groups[k]) == 2}
    checks = dict(first=first, alternate=alternate, overlap=first & alternate,
                  union=union, all_pairs=two, both_images_at_old=two & first & alternate,
                  any_old=two & union)
    totals = {s: [len(ks), sum(labels[k] for k in ks)] for s, ks in checks.items()}
    single = [len(union - two), sum(labels[k] for k in union - two)]
    assert totals["any_old"] == [300, 179] and totals["union"] == [391, 233] and single == [91, 54]
    return ({"old300": union & two, "old391": union},
            dict(totals_n_positive=totals, single_background_overlap=single))
