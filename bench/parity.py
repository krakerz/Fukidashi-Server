"""Compares bench crop texts with the reference `manga_ocr.MangaOcr`.

usage: python3 parity.py <crops dir with crops.json>
Needs `manga-ocr` (a venv); not part of the server.
"""
import json
import os
import sys

from manga_ocr import MangaOcr
from PIL import Image


def main():
    d = sys.argv[1]
    recs = json.load(open(os.path.join(d, "crops.json")))
    # The reference output only depends on the crop images: cache it.
    cache = os.path.join(d, "ref.json")
    refs = json.load(open(cache)) if os.path.exists(cache) else {}
    mocr = None
    same = 0
    diffs = []
    for r in recs:
        if r["file"] not in refs:
            if mocr is None:
                mocr = MangaOcr()
                gen = mocr.model.generation_config
                print("reference generation config:", gen.num_beams, gen.no_repeat_ngram_size, gen.max_length)
            refs[r["file"]] = mocr(Image.open(os.path.join(d, r["file"])))
        ref = refs[r["file"]]
        if ref == r["text"]:
            same += 1
        else:
            diffs.append((r["file"], r["text"], ref))
    json.dump(refs, open(cache, "w"), ensure_ascii=False)
    print(f"identical {same}/{len(recs)} = {100 * same / len(recs):.1f}%")
    for f, rust, ref in diffs:
        print(f"  {f}\n    rust: {rust!r}\n    ref : {ref!r}")


if __name__ == "__main__":
    main()
