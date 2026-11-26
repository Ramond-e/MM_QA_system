"""Check that a grounded answer cites [1] and no other marker."""

import re


def check(answer):
    ids = {int(x) for x in re.findall(r"\[(\d+)\]", answer or "")}
    return {
        "cited": sorted(ids),
        "invalid": sorted(i for i in ids if i != 1),
        "missing": 1 not in ids,
    }
