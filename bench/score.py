"""Scores bench output JSON against the hand ground truth (gt.py).

Same metric as the original analyze.py: a GT bubble is "found" when a predicted
box has its centre within 40 px of the GT box (or IoU > 0.15); "ok" when the
best-matching text has similarity >= 0.6.

usage: python3 score.py <bench out dir> [--overlay <dir> --pages <pages dir>]
"""
import difflib
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gt import GT  # noqa: E402

# GT key -> bench page name (`<archive8>__<stem>`, 1-based file numbering).
PAGES = {"a_03": "2c91800e__003", "a_04": "2c91800e__004", "b_06": "7e339490__006"}


def norm(s):
    return re.sub(r"[\s・…。、！？!?♥♡\.\-—ー～~「」()（）/．]", "", s or "")


def sim(a, b):
    a, b = norm(a), norm(b)
    if not a or not b:
        return 0
    return difflib.SequenceMatcher(None, a, b).ratio()


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


def center_in(p, g, m=40):
    cx, cy = (p[0] + p[2]) / 2, (p[1] + p[3]) / 2
    return g[0] - m <= cx <= g[2] + m and g[1] - m <= cy <= g[3] + m


def main():
    out = sys.argv[1]
    tot = found = ok = 0
    for key, page in PAGES.items():
        d = json.load(open(f"{out}/{page}.json"))
        regs = d["regions"]
        f = o = 0
        used = set()
        print(f"== {key} ({page}): {len(GT[key])} GT, {len(regs)} predicted")
        for gb, gt in GT[key]:
            best = None
            for r in regs:
                if center_in(r["box"], gb) or iou(r["box"], gb) > 0.15:
                    s = sim(r["text"], gt)
                    if best is None or s > best[0]:
                        best = (s, r)
            if best:
                f += 1
                used.add(best[1]["id"])
                o += best[0] >= 0.6
                print(f"  {'OK ' if best[0] >= 0.6 else 'BAD'} {best[0]:.2f} gt={gt!r} pred={best[1]['text']!r}")
            else:
                print(f"  MISS gt={gt!r}")
        print(f"  found {f}/{len(GT[key])} ok {o}; spurious {len(regs) - len(used)}")
        tot += len(GT[key])
        found += f
        ok += o
    print(f"TOTAL found {found}/{tot} text-ok {ok}/{tot}")


if __name__ == "__main__":
    main()
