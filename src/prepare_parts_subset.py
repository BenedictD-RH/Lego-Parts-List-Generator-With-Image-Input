r"""
prepare_parts_subset.py - pick which parts (and how many images per part) to train the classifier on.

Works with any "one folder per part" layout (root/Brick 2 x 4/*.png, root/train/Brick 2 x 4/*.png, ...).
Parts are found by NAME (case, punctuation and "2 x 4" vs "2x4" vs "4 x 2" do not matter); part numbers also work.
Nothing is copied: it writes subset.json, a list of (image path, class, split) that train_classifier.py reads.

    python prepare_parts_subset.py D:\data\lego --list                     # show the part folders that exist
    python prepare_parts_subset.py D:\data\lego --find "slope 45"          # search folder names
    python prepare_parts_subset.py D:\data\lego --starter                  # the parts in starter_parts.csv
    python prepare_parts_subset.py D:\data\lego --classes my_parts.txt     # your list: one part NAME (or number) per line
    python prepare_parts_subset.py D:\data\lego --num-classes 300 --per-class 150
"""
import argparse
import difflib
import json
import os
import random
import zlib
from collections import defaultdict
from pathlib import Path

import re

from part_names import PartNames, canon, id_key

NUMBER_AT_START = re.compile(r"0*\d{2,6}[a-z]?(?![a-z0-9])", re.I)   # '3001', '3069b', '3001.dat', '3001_brick'
NUMBER_ONLY = re.compile(r"0*\d{2,6}[a-z]?(\.dat)?", re.I)             # a whole string that is a part number

IMG_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
WRAPPER_DIRS = {"images", "imgs", "image", "renders", "render", "photos", "data", "train", "val", "valid", "test"}


def discover(root: str) -> dict:
    classes = defaultdict(list)
    for dirpath, _dirs, files in os.walk(root):
        imgs = [f for f in files if os.path.splitext(f)[1].lower() in IMG_EXT]
        if not imgs:
            continue
        p = Path(dirpath)
        name = p.name
        if name.lower() in WRAPPER_DIRS and p.parent != Path(root).parent and p.parent.name:
            name = p.parent.name           # root/Brick 2 x 4/images/*.png -> class "Brick 2 x 4"
        classes[name].extend(str(p / f) for f in imgs)
    return classes


def read_wanted(path: str) -> list:
    """one entry per line: a part name or number; 'number,name' / 'name,number' lines offer both spellings."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if not line or line.lower() in ("part_id,name", "name", "part_id", "part_name"):
            continue
        cands = [line]
        if "," in line:
            first, rest = line.split(",", 1)
            cands += [first.strip(), rest.strip()]
        out.append(cands)
    return out


def find_folder(cands, by_canon, by_id):
    """-> (folder, how) or (None, why). Exact normalised name > part number > unique prefix match."""
    for c in cands:
        if canon(c) in by_canon:
            return by_canon[canon(c)], "name"
    for c in cands:
        if NUMBER_ONLY.fullmatch(c.strip()) and id_key(c) in by_id:
            return by_id[id_key(c)], "number"
    for c in cands:
        k = canon(c)
        pre = [f for ck, f in by_canon.items() if k and ck.startswith(k)]
        if len(pre) == 1:
            return pre[0], "prefix"
        if len(pre) > 1:
            return None, "ambiguous: " + ", ".join(sorted(pre)[:4])
    return None, "not found"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--out", default="subset.json")
    ap.add_argument("--starter", action="store_true", help="use starter_parts.csv (default if nothing else is chosen)")
    ap.add_argument("--classes", help="text file with one part name (or number) per line")
    ap.add_argument("--num-classes", type=int, help="random sample of N classes")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--per-class", type=int, default=300, help="max images per class")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--find", help="print folders whose name contains this text")
    a = ap.parse_args()

    found = discover(a.root)
    print(f"{len(found)} class folders, {sum(len(v) for v in found.values())} images under {a.root}")
    if not found:
        raise SystemExit("no images found - is the path right?")
    if len(found) < 5:
        print("WARNING: very few folders; this does not look like one-folder-per-part. Names:", list(found)[:10])
    if a.find:
        hits = [k for k in sorted(found) if a.find.lower() in k.lower()]
        for k in hits[:100]:
            print(f"  {k}: {len(found[k])}")
        print(f"{len(hits)} match(es)")
        return
    if a.list:
        for k in sorted(found)[:120]:
            print(f"  {k}: {len(found[k])}")
        if len(found) > 120:
            print(f"  ... and {len(found) - 120} more (use --find to search)")
        return

    by_canon, by_id = {}, {}
    for k in found:
        by_canon.setdefault(canon(k), k)
        if NUMBER_AT_START.match(k.strip()):          # only folders that are named by (or start with) a part number
            by_id.setdefault(id_key(k), k)

    if a.classes:
        wanted = read_wanted(a.classes)
    elif a.num_classes:
        names = sorted(found)
        random.Random(a.seed).shuffle(names)
        wanted = [[n] for n in names[:a.num_classes]]
    elif a.all:
        wanted = [[n] for n in sorted(found)]
    else:
        wanted = [[r["name"], r["part_id"]] for r in PartNames().rows]

    chosen, report = [], []
    for cands in wanted:
        folder, how = find_folder(cands, by_canon, by_id)
        if folder and folder not in chosen:
            chosen.append(folder)
            if how != "name":
                report.append(f"  '{cands[0]}' -> folder '{folder}' (matched by {how})")
        elif not folder:
            close = difflib.get_close_matches(canon(cands[0]), list(by_canon), n=3, cutoff=0.6)
            hint = f"   did you mean: {', '.join(by_canon[c] for c in close)}" if close else ""
            report.append(f"  NOT FOUND: '{cands[0]}' ({how}){hint}")
    n_missing = sum(1 for r in report if "NOT FOUND" in r)
    if report:
        print("\n".join(report))
    if not chosen:
        raise SystemExit("none of the requested parts exist in the dataset - check the names with --list / --find")

    rng = random.Random(a.seed)
    items, classes = [], []
    for ci, folder in enumerate(chosen):
        files = sorted(found[folder])
        rng.shuffle(files)
        classes.append(folder)
        for f in files[:a.per_class]:
            split = "val" if (zlib.crc32(f.encode()) % 1000) < a.val_frac * 1000 else "train"
            items.append([f, ci, split])
    n_val = sum(1 for i in items if i[2] == "val")
    Path(a.out).write_text(json.dumps({"root": a.root, "classes": classes, "items": items}))
    print(f"{len(classes)} classes found ({n_missing} not found), {len(items)} images "
          f"({len(items) - n_val} train / {n_val} val) -> {a.out}")


if __name__ == "__main__":
    main()
