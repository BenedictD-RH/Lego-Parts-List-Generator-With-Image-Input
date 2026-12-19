#!/usr/bin/env python
"""
synth_lego.py - synthetic training data for brick instance segmentation (YOLO-seg format).

Builds random LEGO structures (stepped "courses" of bricks/plates/tiles, plus loose heaps) from procedurally
generated parts, renders them with a small numpy z-buffer rasteriser (no Blender, no GPU, runs on Windows),
and writes YOLO segmentation labels where EVERY VISIBLE BRICK IS ONE MASK (top + sides together) - exactly
what SAM could not give us.

    python synth_lego.py --out dataset --n 2000 --workers 4
    python synth_lego.py --out dataset_dbg --n 24 --preview 12          # quick look at labelled samples
    python synth_lego.py --out dataset --n 4000 --size 800 --workers 4
    python synth_lego.py --out dataset_1c --n 4000 --size 800 --single-class   # classes: brick, other
    python synth_lego.py --out dataset_b --n 4000 --no-other                    # doors/windows stay unlabelled

Scene types: hollow HOUSES (openings, door and window panels, overhanging stepped pyramid roof), stepped
"courses" of bricks, and loose heaps.  Doors/windows are labelled as class 'other' so the model learns that
they are NOT bricks.  Lighting varies a lot (low sun, dark top faces, cast shadows, gloss).

Output layout (ultralytics): dataset/images/{train,val}, dataset/labels/{train,val}, dataset/data.yaml
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

# ----------------------------------------------------------------------------- units & catalogue
PITCH, PLATE_H, STUD_H, STUD_R, STUD_SEG, GAP = 8.0, 3.2, 1.7, 2.4, 10, 0.08  # millimetres

CATALOG: dict[str, dict] = {}
for _w, _d in [(1, 1), (1, 2), (1, 3), (1, 4), (1, 6), (1, 8), (2, 2), (2, 3), (2, 4), (2, 6)]:
    CATALOG[f"brick_{_w}x{_d}"] = dict(w=_w, d=_d, h=3, studs=True)
for _w, _d in [(1, 1), (1, 2), (1, 4), (1, 6), (2, 2), (2, 4), (2, 6), (2, 8)]:
    CATALOG[f"plate_{_w}x{_d}"] = dict(w=_w, d=_d, h=1, studs=True)
for _w, _d in [(1, 2), (1, 4), (2, 2)]:
    CATALOG[f"tile_{_w}x{_d}"] = dict(w=_w, d=_d, h=1, studs=False)
CLASS_NAMES = list(CATALOG)
OTHER = "other"   # doors, windows, ... (anything that is not a brick)

COLORS = {  # approximate LEGO colours (sRGB)
    "red": (196, 40, 27), "blue": (13, 105, 171), "yellow": (245, 205, 47), "green": (40, 127, 70),
    "white": (242, 243, 243), "black": (35, 45, 52), "orange": (218, 133, 64), "light_gray": (163, 162, 165),
    "dark_gray": (99, 95, 98), "tan": (215, 197, 153), "dark_red": (123, 46, 47), "lime": (164, 189, 70),
    "dark_blue": (32, 58, 86), "brown": (105, 64, 40),
}


@dataclass
class Placed:
    cls: str
    x: int
    y: int
    z: int      # plates
    fw: int     # footprint along x (studs), after rotation
    fd: int     # footprint along y (studs)
    color: tuple
    h: int = 0              # height in plates
    thin: float = 0.0       # >0: panel of this thickness (mm) centred in its 1-stud-wide footprint


# ----------------------------------------------------------------------------- scene generation
G = 20  # grid size in studs


class Grid:
    def __init__(self):
        self.H = np.zeros((G, G), int)           # surface height in plates
        self.S = np.ones((G, G), bool)           # studs available on the surface (ground counts)
        self.placed: list[Placed] = []

    def support_z(self, x, y, fw, fd):
        if x < 0 or y < 0 or x + fw > G or y + fd > G:
            return None
        sub = self.H[x:x + fw, y:y + fd]
        z = int(sub.max())
        if z > 0 and not ((sub == z) & self.S[x:x + fw, y:y + fd]).any():
            return None  # would rest only on tiles
        return z

    def add(self, cls, x, y, fw, fd, color, z=None, h=None, thin=0.0, register=True):
        if z is None:
            z = self.support_z(x, y, fw, fd)
            if z is None:
                return False
        if h is None:
            h = CATALOG[cls]["h"]
        if register:
            self.H[x:x + fw, y:y + fd] = z + h
            self.S[x:x + fw, y:y + fd] = CATALOG[cls]["studs"]
        self.placed.append(Placed(cls, x, y, z, fw, fd, color, h, thin))
        return True


def _orient(rng, cls):
    s = CATALOG[cls]
    return (s["w"], s["d"]) if rng.random() < 0.5 else (s["d"], s["w"])


def fill_layer(g, rng, palette, x0, y0, W, D, hh, hollow, color, allow_tiles=False, skip=frozenset(), same_prob=0.7):
    """Tile one rectangular layer of height `hh` plates with random parts (cells in `skip` stay empty)."""
    pool = [c for c, s in CATALOG.items() if s["h"] == hh and (s["studs"] or allow_tiles)]
    filled = np.zeros((G, G), bool)

    def allowed(cx, cy):
        if not (0 <= cx < G and 0 <= cy < G and x0 <= cx < x0 + W and y0 <= cy < y0 + D) or (cx, cy) in skip:
            return False
        if hollow:
            return cx in (x0, x0 + W - 1) or cy in (y0, y0 + D - 1)
        return True

    for cx in range(x0, x0 + W):
        for cy in range(y0, y0 + D):
            if filled[cx, cy] or not allowed(cx, cy):
                continue
            chosen = None
            for cand in rng.permutation(pool)[:8]:
                fw, fd = _orient(rng, cand)
                if all(allowed(cx + i, cy + j) and not filled[cx + i, cy + j] for i in range(fw) for j in range(fd)):
                    chosen = (cand, fw, fd)
                    break
            if chosen is None:
                chosen = (f"{'brick' if hh == 3 else 'plate'}_1x1", 1, 1)
            cand, fw, fd = chosen
            col = color if rng.random() < same_prob else palette[int(rng.integers(len(palette)))]
            if g.add(cand, cx, cy, fw, fd, col):
                filled[cx:cx + fw, cy:cy + fd] = True


def build_courses(rng, palette) -> Grid:
    g = Grid()
    W, D = int(rng.integers(4, 13)), int(rng.integers(4, 13))
    x0, y0 = (G - W) // 2, (G - D) // 2
    n_layers = int(rng.integers(2, 9))
    for L in range(n_layers):
        if L > 0 and rng.random() < 0.45:
            x0, y0, W, D = x0 + 1, y0 + 1, W - 2, D - 2
        if W < 1 or D < 1:
            break
        plate_layer = rng.random() < 0.2
        hollow = (not plate_layer) and W >= 3 and D >= 3 and rng.random() < 0.3
        fill_layer(g, rng, palette, x0, y0, W, D, 1 if plate_layer else 3, hollow,
                   palette[int(rng.integers(len(palette)))], allow_tiles=plate_layer and L == n_layers - 1)
    return g


def build_scatter(rng, palette) -> Grid:
    g = Grid()
    win = int(rng.integers(5, 13))
    ox, oy = int(rng.integers(0, G - win + 1)), int(rng.integers(0, G - win + 1))
    names = list(CATALOG)
    for _ in range(int(rng.integers(12, 60))):
        cls = names[int(rng.integers(len(names)))]
        fw, fd = _orient(rng, cls)
        x, y = ox + int(rng.integers(0, max(1, win - fw + 1))), oy + int(rng.integers(0, max(1, win - fd + 1)))
        z = g.support_z(x, y, fw, fd)
        if z is None or z > 15:
            continue
        g.add(cls, x, y, fw, fd, palette[int(rng.integers(len(palette)))])
    return g


def build_house(rng, palette) -> Grid:
    """Hollow walls with a door and a window opening, optional base plate, overhanging stepped pyramid roof."""
    g = Grid()
    W, D = int(rng.integers(5, 10)), int(rng.integers(5, 10))
    x0, y0 = (G - W) // 2, (G - D) // 2
    pick = lambda i: palette[i % len(palette)]
    wall_col, roof_col, base_col = pick(0), pick(1), pick(2)
    base_h = 0
    if rng.random() < 0.7:
        fill_layer(g, rng, palette, x0 - 1, y0 - 1, W + 2, D + 2, 1, False, base_col, same_prob=0.9)
        base_h = 1

    n_walls = int(rng.integers(3, 8))

    def opening(side, width):
        """cells of an opening in wall `side` (0:-y 1:+y 2:-x 3:+x) -> (cells, x, y, fw, fd)"""
        length = W if side < 2 else D
        a = int(rng.integers(1, max(2, length - width)))
        if side < 2:
            yy = y0 if side == 0 else y0 + D - 1
            return {(x0 + a + k, yy) for k in range(width)}, x0 + a, yy, width, 1
        xx = x0 if side == 2 else x0 + W - 1
        return {(xx, y0 + a + k) for k in range(width)}, xx, y0 + a, 1, width

    d_side = int(rng.integers(4))
    d_cells, dx, dy, dfw, dfd = opening(d_side, int(rng.integers(2, 4)))
    dc = min(n_walls - 1, int(rng.integers(3, 6)))
    w_side = int(rng.choice([s for s in range(4) if s != d_side]))
    w_cells, wx, wy, wfw, wfd = opening(w_side, 2)
    wc0 = int(rng.integers(1, max(2, n_walls - 1)))
    wcn = 2 if wc0 + 2 <= n_walls else 1

    for L in range(n_walls):
        skip = set()
        if L < dc:
            skip |= d_cells
        if wc0 <= L < wc0 + wcn:
            skip |= w_cells
        fill_layer(g, rng, palette, x0, y0, W, D, 3, True, wall_col, skip=frozenset(skip), same_prob=0.88)

    cols = list(COLORS.values())
    g.add("other_door", dx, dy, dfw, dfd, cols[int(rng.integers(len(cols)))], z=base_h, h=3 * dc, thin=2.0, register=False)
    g.add("other_window", wx, wy, wfw, wfd, cols[int(rng.integers(len(cols)))], z=base_h + 3 * wc0, h=3 * wcn,
          thin=1.2, register=False)

    # roof: overhang layer, then shrink by one stud per side (pyramid); sometimes a flat slab first
    rx0, ry0, RW, RD = x0 - 1, y0 - 1, W + 2, D + 2
    n_roof = 0
    while RW >= 1 and RD >= 1 and n_roof < 7:
        plate = rng.random() < 0.2
        fill_layer(g, rng, palette, rx0, ry0, RW, RD, 1 if plate else 3, False,
                   roof_col, allow_tiles=False, same_prob=0.85)
        n_roof += 1
        if rng.random() < 0.85 or n_roof >= 2:
            rx0, ry0, RW, RD = rx0 + 1, ry0 + 1, RW - 2, RD - 2
        if rng.random() < 0.08:
            break
    return g


# ----------------------------------------------------------------------------- geometry
def _extent(p: Placed):
    x0, y0 = p.x * PITCH + GAP, p.y * PITCH + GAP
    x1, y1 = (p.x + p.fw) * PITCH - GAP, (p.y + p.fd) * PITCH - GAP
    if p.thin:
        if p.fw == 1:
            cx = (p.x + 0.5) * PITCH
            x0, x1 = cx - p.thin / 2, cx + p.thin / 2
        else:
            cy = (p.y + 0.5) * PITCH
            y0, y1 = cy - p.thin / 2, cy + p.thin / 2
    return x0, y0, p.z * PLATE_H, x1, y1, (p.z + p.h) * PLATE_H


def quad_grid(o, U, Vv, nu, nv, n):
    """nu x nv grid of quads (2 triangles each) spanning o + s*U + t*Vv. Small cells -> per-cell shadows."""
    ii, jj = np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij")
    ii, jj = ii.ravel()[:, None], jj.ravel()[:, None]
    o = np.array(o, np.float32)
    u, v = np.array(U, np.float32) / nu, np.array(Vv, np.float32) / nv
    p00 = o + ii * u + jj * v
    p10, p11, p01 = p00 + u, p00 + u + v, p00 + v
    V = np.concatenate([np.stack([p00, p10, p11], 1), np.stack([p00, p11, p01], 1)])
    return V.astype(np.float32), np.tile(np.array(n, np.float32), (len(V), 1))


def part_mesh(p: Placed):
    x0, y0, z0, x1, y1, z1 = _extent(p)
    nz = max(1, math.ceil(p.h / 3))
    parts = [
        quad_grid((x0, y0, z1), (x1 - x0, 0, 0), (0, y1 - y0, 0), p.fw, p.fd, (0, 0, 1)),            # top
        quad_grid((x0, y0, z0), (x1 - x0, 0, 0), (0, 0, z1 - z0), p.fw, nz, (0, -1, 0)),             # -y
        quad_grid((x0, y1, z0), (x1 - x0, 0, 0), (0, 0, z1 - z0), p.fw, nz, (0, 1, 0)),              # +y
        quad_grid((x0, y0, z0), (0, y1 - y0, 0), (0, 0, z1 - z0), p.fd, nz, (-1, 0, 0)),             # -x
        quad_grid((x1, y0, z0), (0, y1 - y0, 0), (0, 0, z1 - z0), p.fd, nz, (1, 0, 0)),              # +x
    ]
    Vs, Ns = [a for a, _ in parts], [b for _, b in parts]
    if p.cls in CATALOG and CATALOG[p.cls]["studs"]:
        ang = np.linspace(0, 2 * np.pi, STUD_SEG + 1)
        for i in range(p.fw):
            for j in range(p.fd):
                cx, cy = (p.x + i + 0.5) * PITCH, (p.y + j + 0.5) * PITCH
                zt = z1 + STUD_H
                ca, sa = np.cos(ang) * STUD_R, np.sin(ang) * STUD_R
                for k in range(STUD_SEG):
                    a0, a1 = (cx + ca[k], cy + sa[k]), (cx + ca[k + 1], cy + sa[k + 1])
                    nm = np.array([np.cos((ang[k] + ang[k + 1]) / 2), np.sin((ang[k] + ang[k + 1]) / 2), 0])
                    Vs.append(np.array([[(*a0, z1), (*a1, z1), (*a1, zt)], [(*a0, z1), (*a1, zt), (*a0, zt)]], np.float32))
                    Ns.append(np.array([nm, nm], np.float32))
                    Vs.append(np.array([[(cx, cy, zt), (*a0, zt), (*a1, zt)]], np.float32))
                    Ns.append(np.array([[0, 0, 1]], np.float32))
    return np.concatenate(Vs), np.concatenate(Ns)


def shadow_lit(cent, nrm, part_idx, boxes, ldir, rng, samples=4, jitter=0.07, chunk=3000):
    """Fraction of light reaching each triangle (ray vs part boxes, jittered light dir -> soft penumbra)."""
    lit = np.zeros(len(cent), np.float32)
    bmin, bmax = boxes[None, :, :3], boxes[None, :, 3:]
    org = cent + nrm * 0.08
    for _ in range(samples):
        d = ldir + rng.normal(0, jitter, 3)
        d = d / np.linalg.norm(d)
        inv = 1.0 / np.where(np.abs(d) < 1e-6, 1e-6, d)
        for s in range(0, len(cent), chunk):
            o = org[s:s + chunk, None, :]
            t1, t2 = (bmin - o) * inv, (bmax - o) * inv
            tmin, tmax = np.minimum(t1, t2).max(2), np.maximum(t1, t2).min(2)
            hit = tmax > np.maximum(tmin, 0.0)
            hit[np.arange(len(o)), part_idx[s:s + chunk]] = False
            lit[s:s + chunk] += ~hit.any(1)
    return lit / samples


# ----------------------------------------------------------------------------- rendering
def rasterise(uv, wz, W, H):
    """uv: (T,3,2) pixel coords, wz: (T,3) 1/depth. Returns triangle-id buffer (-1 = none)."""
    zbuf = np.zeros((H, W), np.float32)
    tid = np.full((H, W), -1, np.int32)
    for t in range(len(uv)):
        (x0, y0), (x1, y1), (x2, y2) = uv[t]
        minx, maxx = max(int(math.floor(min(x0, x1, x2))), 0), min(int(math.ceil(max(x0, x1, x2))), W - 1)
        miny, maxy = max(int(math.floor(min(y0, y1, y2))), 0), min(int(math.ceil(max(y0, y1, y2))), H - 1)
        if minx > maxx or miny > maxy:
            continue
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-9:
            continue
        gx = np.arange(minx, maxx + 1, dtype=np.float32)[None, :] + 0.5
        gy = np.arange(miny, maxy + 1, dtype=np.float32)[:, None] + 0.5
        a = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / den
        b = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / den
        c = 1.0 - a - b
        inside = (a >= -1e-6) & (b >= -1e-6) & (c >= -1e-6)
        if not inside.any():
            continue
        w = a * wz[t, 0] + b * wz[t, 1] + c * wz[t, 2]
        zs = zbuf[miny:maxy + 1, minx:maxx + 1]
        upd = inside & (w > zs)
        zs[upd] = w[upd]
        tid[miny:maxy + 1, minx:maxx + 1][upd] = t
    return tid


def render_scene(placed: list[Placed], rng, size=640, ssaa=1):
    meshes = [part_mesh(p) for p in placed]
    V = np.concatenate([m[0] for m in meshes])
    N = np.concatenate([m[1] for m in meshes])
    inst = np.concatenate([np.full(len(m[0]), i + 1, np.int32) for i, m in enumerate(meshes)])
    base = np.array([placed[i - 1].color for i in inst], np.float32) / 255.0

    # camera
    allv = V.reshape(-1, 3)
    target = (allv.min(0) + allv.max(0)) / 2
    radius = float(np.linalg.norm(allv.max(0) - allv.min(0)) / 2)
    az, el = rng.uniform(0, 2 * np.pi), np.deg2rad(rng.uniform(22, 62))
    dist = radius * rng.uniform(2.6, 4.0)
    eye = target + dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    fwd = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)

    # back-face culling
    cen = V.mean(1)
    keep = ((N * (eye - cen)).sum(1) > 0)
    V, N, inst, base = V[keep], N[keep], inst[keep], base[keep]
    rel = V - eye
    xc, yc, zc = rel @ right, rel @ up, rel @ fwd
    ok = (zc > 1.0).all(1)
    V, N, inst, base, xc, yc, zc = V[ok], N[ok], inst[ok], base[ok], xc[ok], yc[ok], zc[ok]

    un, vn = xc / zc, -yc / zc                              # normalised image coords (f = 1)
    bw, bh = un.max() - un.min(), vn.max() - vn.min()
    S = size * ssaa
    fill = rng.uniform(0.55, 0.92)
    s = fill * S / max(bw, bh)
    slack = (1 - fill) * S / 2
    cx0 = S / 2 + rng.uniform(-slack, slack) * 0.8 - s * (un.min() + un.max()) / 2
    cy0 = S / 2 + rng.uniform(-slack, slack) * 0.8 - s * (vn.min() + vn.max()) / 2
    uv = np.stack([un * s + cx0, vn * s + cy0], -1).astype(np.float32)
    tid = rasterise(uv, (1.0 / zc).astype(np.float32), S, S)

    # lighting (per triangle): random sun direction (low sun -> dark tops), cast shadows, ambient, gloss
    el_l, az_l = np.deg2rad(rng.uniform(12, 85)), rng.uniform(0, 2 * np.pi)
    ldir = np.array([np.cos(el_l) * np.cos(az_l), np.cos(el_l) * np.sin(az_l), np.sin(el_l)])
    boxes = np.array([_extent(p) for p in placed], np.float32)
    lit = shadow_lit(V.mean(1), N, inst - 1, boxes, ldir, rng)
    diff = np.clip(N @ ldir, 0, 1) * lit
    amb = rng.uniform(0.28, 0.55)
    sky = amb * (0.75 + 0.5 * np.clip(N[:, 2], 0, 1))
    fill_l = 0.10 * np.clip(N @ (-fwd), 0, 1)
    inten = sky + rng.uniform(0.35, 0.8) * diff + fill_l
    half = ldir - fwd
    half /= np.linalg.norm(half)
    spec = rng.uniform(0.0, 0.35) * np.clip(N @ half, 0, 1) ** rng.uniform(15, 80) * lit
    jit = rng.uniform(0.94, 1.06, len(placed) + 1)[inst]
    tri_rgb = np.clip(base * (inten * jit)[:, None] + spec[:, None], 0, 1)

    fg = tid >= 0
    ids = np.where(fg, inst[np.clip(tid, 0, None)], 0).astype(np.int32)
    img = np.zeros((S, S, 3), np.float32)
    img[fg] = tri_rgb[tid[fg]]

    # seams: darken where the instance id changes (strength varies, some scenes almost seamless)
    edge = np.zeros((S, S), bool)
    edge[:, 1:] |= ids[:, 1:] != ids[:, :-1]
    edge[1:, :] |= ids[1:, :] != ids[:-1, :]
    edge &= fg
    img[edge] *= rng.uniform(0.7, 0.95)

    # background + soft shadow
    g0 = rng.uniform(0.90, 1.0)
    grad = np.linspace(g0, g0 - rng.uniform(0, 0.08), S, dtype=np.float32)[:, None, None]
    tint = 1 + rng.uniform(-0.02, 0.02, 3).astype(np.float32)
    bg = np.clip(np.broadcast_to(grad, (S, S, 3)) * tint, 0, 1).copy()
    m = fg.astype(np.float32)
    sh = np.roll(m, (int(0.035 * S), int(0.02 * S)), (0, 1))
    sh = cv2.GaussianBlur(sh, (0, 0), 0.018 * S) * (1 - m)
    bg *= (1 - rng.uniform(0.1, 0.3) * sh)[..., None]
    img = np.where(fg[..., None], img, bg)

    if ssaa > 1:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        ids = ids[ssaa // 2::ssaa, ssaa // 2::ssaa]
    img = (img * 255).astype(np.uint8)[..., ::-1]  # BGR for OpenCV
    return img, ids


def augment(img, rng):
    if rng.random() < 0.7:
        sigma = rng.uniform(0.3, 1.0)
        img = cv2.GaussianBlur(img, (0, 0), sigma)
    img = img.astype(np.float32)
    img = img * rng.uniform(0.85, 1.1) + rng.uniform(-12, 12)
    img += rng.normal(0, rng.uniform(0, 4), img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def instance_polygons(ids, min_px):
    polys = {}
    for i in np.unique(ids):
        if i == 0:
            continue
        m = (ids == i).astype(np.uint8)
        if m.sum() < min_px:
            continue
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(c) < min_px * 0.8:
            continue
        c = cv2.approxPolyDP(c, 0.8, True).reshape(-1, 2)
        if len(c) >= 3:
            polys[int(i)] = c
    return polys


# ----------------------------------------------------------------------------- dataset writer
def make_sample(args):
    idx, out, size, ssaa, single, seed, split, preview, include_other, n_classes = args
    rng = np.random.default_rng(seed * 1_000_003 + idx)
    names = list(COLORS)
    palette = [COLORS[names[i]] for i in rng.permutation(len(names))[:int(rng.integers(2, 5))]]
    for _ in range(10):
        u = rng.random()
        g = (build_house if u < 0.4 else build_courses if u < 0.75 else build_scatter)(rng, palette)
        if len(g.placed) >= 3:
            break
    img, ids = render_scene(g.placed, rng, size, ssaa)
    polys = instance_polygons(ids, min_px=max(40, int(0.00018 * size * size)))
    img = augment(img, rng)

    name = f"{idx:06d}"
    cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(85, 97))])
    counts, lines = {}, []
    for i, poly in polys.items():
        cname = g.placed[i - 1].cls
        if cname.startswith(OTHER):
            if not include_other:
                continue
            cname, cid = OTHER, n_classes - 1
        else:
            cid = 0 if single else CLASS_NAMES.index(cname)
        counts[cname] = counts.get(cname, 0) + 1
        pts = (poly / size).clip(0, 1).reshape(-1)
        lines.append(f"{cid} " + " ".join(f"{v:.5f}" for v in pts))
    (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines))

    if preview:
        ov = img.copy()
        r2 = np.random.default_rng(3)
        for i, poly in polys.items():
            col = r2.integers(40, 255, 3).tolist()
            layer = ov.copy()
            cv2.fillPoly(layer, [poly.astype(np.int32)], col)
            ov = cv2.addWeighted(layer, 0.45, ov, 0.55, 0)
            cv2.polylines(ov, [poly.astype(np.int32)], True, col, 1)
        (out / "preview").mkdir(exist_ok=True)
        cv2.imwrite(str(out / "preview" / f"{name}.jpg"), ov)
    return counts, len(polys)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="dataset")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--ssaa", type=int, default=1, help="supersampling factor (2 = smoother edges, 4x slower)")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--single-class", action="store_true", help="one 'brick' class instead of one class per part type")
    ap.add_argument("--no-other", action="store_true", help="do not label doors/windows (they stay background)")
    ap.add_argument("--preview", type=int, default=0, help="write labelled overlays for the first N samples")
    a = ap.parse_args()

    out = Path(a.out).resolve()
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    n_val = max(1, int(a.n * a.val_frac))
    names = ["brick"] if a.single_class else list(CLASS_NAMES)
    if not a.no_other:
        names.append(OTHER)
    jobs = [(i, out, a.size, a.ssaa, a.single_class, a.seed, "val" if i < n_val else "train", i < a.preview,
             not a.no_other, len(names)) for i in range(a.n)]
    t0, tot, inst = time.time(), {}, 0
    if a.workers > 1:
        with Pool(a.workers) as pool:
            it = pool.imap_unordered(make_sample, jobs, chunksize=4)
            res = []
            for k, r in enumerate(it, 1):
                res.append(r)
                if k % 50 == 0:
                    print(f"  {k}/{a.n}  ({(time.time() - t0) / k:.2f}s/img)", flush=True)
    else:
        res = []
        for k, j in enumerate(jobs, 1):
            res.append(make_sample(j))
            if k % 20 == 0:
                print(f"  {k}/{a.n}  ({(time.time() - t0) / k:.2f}s/img)", flush=True)
    for c, n in res:
        inst += n
        for k, v in c.items():
            tot[k] = tot.get(k, 0) + v

    yaml = [f"path: {out.as_posix()}", "train: images/train", "val: images/val", f"nc: {len(names)}", "names:"]
    yaml += [f"  {i}: {n}" for i, n in enumerate(names)]
    (out / "data.yaml").write_text("\n".join(yaml) + "\n")
    (out / "stats.json").write_text(json.dumps(dict(images=a.n, instances=inst, per_class=tot), indent=2))
    print(f"done: {a.n} images, {inst} labelled bricks in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()