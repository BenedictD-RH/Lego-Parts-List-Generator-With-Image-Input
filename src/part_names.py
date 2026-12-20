"""
part_names.py - match part NAMES ("Brick 2 x 4", "brick_2x4", "Plate 4 x 2", ...) between the dataset folders,
starter_parts.csv and the classifier output. Names are normalised so that case, punctuation, spacing, 'x' vs '×'
and the order of the two dimensions do not matter.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path


def canon(name: str) -> str:
    """'Brick 2 x 4' / 'brick_4x2' / 'Brick, 2×4' -> 'brick2x4'  (dimensions sorted, punctuation dropped)."""
    s = name.lower().replace("×", "x")
    s = re.sub(r"\.(dat|png|jpe?g|webp)$", "", s)

    def dims(m):
        a, b = sorted((int(m.group(1)), int(m.group(2))))
        return f" {a}x{b} "

    s = re.sub(r"(\d+)\s*x\s*(\d+)", dims, s)
    return re.sub(r"[^a-z0-9]+", "", s)


def id_key(part_id: str) -> str:
    """'3001', '3001.dat', '003001' -> '3001'."""
    m = re.match(r"[0-9a-z]+", part_id.lower().strip())
    return (m.group(0) if m else part_id.lower()).lstrip("0") or "0"


class PartNames:
    """starter_parts.csv (part_id,name) with lookups by id and by normalised name."""

    def __init__(self, path: str | None = None):
        path = path or str(Path(__file__).with_name("starter_parts.csv"))
        try:
            self.rows = list(csv.DictReader(open(path, encoding="utf-8")))
        except FileNotFoundError:
            self.rows = []
        self.by_id = {id_key(r["part_id"]): (r["part_id"], r["name"]) for r in self.rows}
        self.by_name = {canon(r["name"]): (r["part_id"], r["name"]) for r in self.rows}

    def resolve(self, label: str) -> tuple[str, str]:
        """classifier label (a dataset folder name, or a part number) -> (part number or '', display name)."""
        hit = self.by_name.get(canon(label))
        if hit:
            return hit[0], label          # keep the dataset's own spelling as the display name
        hit = self.by_id.get(id_key(label))
        if hit:
            return hit[0], hit[1]
        return "", label
