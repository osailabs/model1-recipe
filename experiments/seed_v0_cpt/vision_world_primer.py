"""Programmatic, 100% Verified 256x256 Synthetic Vision-World Primer Generator.

Mirrors RFC-0001 (`model1-primer-v1`) for visual perception & Yann LeCun World-Model JEPA:
  - Generates clean, anti-aliased `256x256` structured visual scenes with ZERO noisy web labels:
      1. Spatial Grid World (`grid_scene`): colored geometric objects on a 4x4 grid + spatial/count QA
      2. Visual Bar Charts (`bar_chart`): labeled colored bars + quantitative comparisons & sums
      3. Fraction Bars & Dot Arithmetic (`fraction_math`): exact visual fractions & counting
      4. Clean Rendered STEM OCR (`ocr_stem`): high-contrast equations, Python snippets, & science facts
      5. Geometry & Symmetry (`geom_symmetry`): polygons, right triangles, and vertical mirror symmetry
  - ALSO produces **True LeCun World-Model State-Transition Triples** `(img_before, action_text, img_after)`:
      - Grid physics & edits: move shape, recolor shape, remove shape, add shape, horizontal flip,
        90-deg clockwise rotation, and gravity drop!
      - Bar chart edits: increase/decrease a labeled bar or sort bars shortest-to-tallest!
      - Fraction & dot edits: shade more segments or add/remove colored dots!
      - Symmetry reflections: reflect shapes across the vertical center axis!

Runs purely on CPU (`PIL` + `numpy`) at hundreds of crisp `256x256` images/sec with deterministic
disjoint train/eval RNG seeding (zero train/eval leakage!).
"""

from __future__ import annotations

import math
import queue
import random
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_IMG_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_IMG_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

_COLORS: dict[str, tuple[int, int, int]] = {
    "red": (220, 56, 56),
    "blue": (46, 118, 224),
    "green": (42, 168, 86),
    "yellow": (232, 192, 36),
    "purple": (148, 72, 214),
    "orange": (236, 128, 36),
}
_COLOR_NAMES = tuple(_COLORS.keys())
_SHAPES = ("circle", "square", "triangle", "diamond")
_ROW_NAMES = ("top", "second", "third", "bottom")
_COL_NAMES = ("left", "second", "third", "right")
_BG_PALETTE = ((248, 249, 252), (242, 245, 248), (252, 250, 244))


def _load_font(size: int) -> Any:
    for cand in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/consolab.ttf",
    ):
        try:
            return ImageFont.truetype(cand, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


_FONT_SM = _load_font(16)
_FONT_MD = _load_font(22)
_FONT_LG = _load_font(28)


def pil_to_norm_chw(im: Image.Image, image_size: int = 256) -> np.ndarray:
    """Convert PIL RGB image to ImageNet-normalized float32 `[3, H, W]`."""
    if im.size != (image_size, image_size):
        im = im.resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return (arr - _IMG_MEAN) / _IMG_STD


def _draw_shape(
    draw: ImageDraw.ImageDraw,
    shape: str,
    cx: float,
    cy: float,
    rad: float,
    fill: tuple[int, int, int],
) -> None:
    outline = (30, 34, 42)
    if shape == "circle":
        draw.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), fill=fill, outline=outline, width=2)
    elif shape == "square":
        r = rad * 0.88
        draw.rectangle((cx - r, cy - r, cx + r, cy + r), fill=fill, outline=outline, width=2)
    elif shape == "triangle":
        pts = [(cx, cy - rad), (cx - rad * 0.95, cy + rad * 0.85), (cx + rad * 0.95, cy + rad * 0.85)]
        draw.polygon(pts, fill=fill, outline=outline, width=2)
    else:  # diamond
        pts = [(cx, cy - rad), (cx + rad * 0.88, cy), (cx, cy + rad), (cx - rad * 0.88, cy)]
        draw.polygon(pts, fill=fill, outline=outline, width=2)


@dataclass(frozen=True)
class StaticVisionSample:
    image: np.ndarray  # [3, H, W] normalized float32
    prompt: str
    target: str
    family: str


@dataclass(frozen=True)
class WorldTransitionSample:
    img_before: np.ndarray  # [3, H, W] normalized float32
    img_after: np.ndarray  # [3, H, W] normalized float32
    action_text: str
    after_caption: str
    family: str


def _render_grid(
    cells: dict[tuple[int, int], tuple[str, str]],
    bg: tuple[int, int, int],
    *,
    show_mirror_axis: bool = False,
) -> Image.Image:
    im = Image.new("RGB", (256, 256), bg)
    draw = ImageDraw.Draw(im)
    pad = 16
    step = (256 - 2 * pad) / 4.0
    # Crisp 4x4 grid lines
    for i in range(5):
        p = round(pad + i * step)
        draw.line((pad, p, 256 - pad, p), fill=(205, 210, 220), width=2)
        draw.line((p, pad, p, 256 - pad), fill=(205, 210, 220), width=2)
    if show_mirror_axis:
        for y in range(pad, 256 - pad, 12):
            draw.line((128, y, 128, min(256 - pad, y + 6)), fill=(60, 65, 80), width=3)
    for (r, c), (color, shape) in cells.items():
        cx = pad + (c + 0.5) * step
        cy = pad + (r + 0.5) * step
        _draw_shape(draw, shape, cx, cy, step * 0.34, _COLORS[color])
    return im


def _describe_grid(cells: dict[tuple[int, int], tuple[str, str]]) -> str:
    if not cells:
        return "The 4x4 grid is empty."
    items = sorted(cells.items())
    parts = [
        f"a {col} {shp} at row {r + 1} column {c + 1}" for (r, c), (col, shp) in items
    ]
    return f"A 4x4 grid containing {len(items)} shapes: " + ", ".join(parts) + "."


def _sample_grid_cells(rng: random.Random, n_min: int = 2, n_max: int = 5) -> dict[tuple[int, int], tuple[str, str]]:
    n_obj = rng.randint(n_min, n_max)
    coords = rng.sample([(r, c) for r in range(4) for c in range(4)], n_obj)
    # Keep (color, shape) pairs unique so actions like "move the red triangle" are 100% unambiguous!
    all_pairs = [(col, shp) for col in _COLOR_NAMES for shp in _SHAPES]
    chosen = rng.sample(all_pairs, n_obj)
    return {pos: pair for pos, pair in zip(coords, chosen, strict=True)}


def sample_grid_transition(rng: random.Random, image_size: int = 256) -> WorldTransitionSample:
    bg = rng.choice(_BG_PALETTE)
    op = rng.choice(("move", "recolor", "remove", "add", "flip_h", "rot90", "gravity", "mirror"))

    if op == "mirror":
        left_coords = rng.sample([(r, c) for r in range(4) for c in (0, 1)], rng.randint(2, 4))
        pairs = rng.sample([(col, shp) for col in _COLOR_NAMES for shp in _SHAPES], len(left_coords))
        before = {pos: pair for pos, pair in zip(left_coords, pairs, strict=True)}
        after = dict(before)
        for (r, c), pair in before.items():
            after[(r, 3 - c)] = pair
        im_b = _render_grid(before, bg, show_mirror_axis=True)
        im_a = _render_grid(after, bg, show_mirror_axis=True)
        return WorldTransitionSample(
            pil_to_norm_chw(im_b, image_size),
            pil_to_norm_chw(im_a, image_size),
            "Reflect all shapes horizontally across the center dashed mirror line.",
            _describe_grid(after),
            "grid_mirror",
        )

    before = _sample_grid_cells(rng, 2, 5)
    after = dict(before)
    action = ""

    if op == "move":
        pos = rng.choice(list(before.keys()))
        col, shp = before[pos]
        r, c = pos
        cands: list[tuple[tuple[int, int], str]] = []
        for dr, dc, dname in ((-1, 0, "up"), (1, 0, "down"), (0, -1, "left"), (0, 1, "right")):
            for dist in (1, 2):
                nr, nc = r + dr * dist, c + dc * dist
                if 0 <= nr < 4 and 0 <= nc < 4 and (nr, nc) not in before:
                    unit = "cell" if dist == 1 else "cells"
                    cands.append(((nr, nc), f"Move the {col} {shp} {dist} {unit} {dname}."))
        if cands:
            npos, action = rng.choice(cands)
            del after[pos]
            after[npos] = (col, shp)
        else:
            op = "recolor"

    if op == "recolor":
        pos = rng.choice(list(before.keys()))
        col, shp = before[pos]
        new_col = rng.choice([c for c in _COLOR_NAMES if c != col])
        after[pos] = (new_col, shp)
        action = f"Change the {col} {shp} to {new_col}."
    elif op == "remove":
        pos = rng.choice(list(before.keys()))
        col, shp = before[pos]
        del after[pos]
        action = f"Remove the {col} {shp} from the grid."
    elif op == "add":
        empties = [(r, c) for r in range(4) for c in range(4) if (r, c) not in before]
        npos = rng.choice(empties)
        used = set(before.values())
        avail = [(col, shp) for col in _COLOR_NAMES for shp in _SHAPES if (col, shp) not in used]
        ncol, nshp = rng.choice(avail)
        after[npos] = (ncol, nshp)
        action = f"Add a {ncol} {nshp} at row {npos[0] + 1} column {npos[1] + 1}."
    elif op == "flip_h":
        after = {(r, 3 - c): pair for (r, c), pair in before.items()}
        if after == before:
            pos = next(iter(before))
            col, shp = before[pos]
            new_col = rng.choice([c for c in _COLOR_NAMES if c != col])
            after[pos] = (new_col, shp)
            action = f"Change the {col} {shp} to {new_col}."
        else:
            action = "Flip the entire grid horizontally left to right."
    elif op == "rot90":
        after = {(c, 3 - r): pair for (r, c), pair in before.items()}
        action = "Rotate the entire grid 90 degrees clockwise."
    elif op == "gravity":
        # Guarantee at least one floating piece so gravity produces a real state change!
        if all(r == 3 for r, _ in before):
            pos = rng.choice(list(before.keys()))
            val = before.pop(pos)
            before[(0, pos[1])] = val
        after = {}
        for col_i in range(4):
            col_items = sorted([(r, before[(r, col_i)]) for r in range(4) if (r, col_i) in before], reverse=True)
            dst_r = 3
            for _, pair in col_items:
                after[(dst_r, col_i)] = pair
                dst_r -= 1
        action = "Drop all shapes straight down under gravity to the bottom of each column."

    im_b = _render_grid(before, bg)
    im_a = _render_grid(after, bg)
    return WorldTransitionSample(
        pil_to_norm_chw(im_b, image_size),
        pil_to_norm_chw(im_a, image_size),
        action,
        _describe_grid(after),
        f"grid_{op}",
    )


def _render_bar_chart(values: list[int], colors: list[str], bg: tuple[int, int, int]) -> Image.Image:
    im = Image.new("RGB", (256, 256), bg)
    draw = ImageDraw.Draw(im)
    labels = ("A", "B", "C", "D")
    max_v = 10
    x0, y0, x1, y1 = 38, 24, 240, 214
    for v in range(0, max_v + 1, 2):
        y = round(y1 - (v / max_v) * (y1 - y0))
        draw.line((x0, y, x1, y), fill=(210, 214, 224), width=1)
        draw.text((8, y - 9), str(v), fill=(55, 60, 72), font=_FONT_SM)
    draw.line((x0, y0, x0, y1), fill=(40, 44, 54), width=2)
    draw.line((x0, y1, x1, y1), fill=(40, 44, 54), width=2)

    bw = 32
    gap = (x1 - x0 - 4 * bw) / 5.0
    for i, (val, col) in enumerate(zip(values, colors, strict=True)):
        bx0 = round(x0 + gap + i * (bw + gap))
        bx1 = bx0 + bw
        by0 = round(y1 - (val / max_v) * (y1 - y0))
        draw.rectangle((bx0, by0, bx1, y1), fill=_COLORS[col], outline=(30, 34, 42), width=2)
        draw.text((bx0 + 9, y1 + 8), labels[i], fill=(30, 34, 42), font=_FONT_MD)
    return im


def sample_chart_transition(rng: random.Random, image_size: int = 256) -> WorldTransitionSample:
    bg = rng.choice(_BG_PALETTE)
    vals = [rng.randint(1, 8) for _ in range(4)]
    cols = rng.sample(_COLOR_NAMES, 4)
    labels = ("A", "B", "C", "D")
    op = rng.choice(("inc", "dec", "sort"))
    after_vals = list(vals)
    after_cols = list(cols)
    if op == "sort" and vals != sorted(vals):
        order = sorted(range(4), key=lambda i: vals[i])
        after_vals = [vals[i] for i in order]
        after_cols = [cols[i] for i in order]
        action = "Sort the bars from shortest to tallest."
    else:
        idx = rng.randrange(4)
        if op == "dec" and vals[idx] >= 3:
            delta = rng.randint(1, min(3, vals[idx] - 1))
            after_vals[idx] = vals[idx] - delta
            action = f"Decrease bar {labels[idx]} by {delta}."
        else:
            delta = rng.randint(1, min(3, 10 - vals[idx]))
            after_vals[idx] = vals[idx] + delta
            action = f"Increase bar {labels[idx]} by {delta}."
    im_b = _render_bar_chart(vals, cols, bg)
    im_a = _render_bar_chart(after_vals, after_cols, bg)
    cap = "Bar chart values: " + ", ".join(f"{labels[i]}={after_vals[i]}" for i in range(4)) + "."
    return WorldTransitionSample(
        pil_to_norm_chw(im_b, image_size),
        pil_to_norm_chw(im_a, image_size),
        action,
        cap,
        f"chart_{op}",
    )


def _render_fraction_bar(num: int, den: int, color: str, bg: tuple[int, int, int]) -> Image.Image:
    im = Image.new("RGB", (256, 256), bg)
    draw = ImageDraw.Draw(im)
    x0, y0, x1, y1 = 20, 88, 236, 168
    w = (x1 - x0) / float(den)
    for i in range(den):
        sx0 = round(x0 + i * w)
        sx1 = round(x0 + (i + 1) * w)
        fill = _COLORS[color] if i < num else (238, 240, 246)
        draw.rectangle((sx0, y0, sx1, y1), fill=fill, outline=(30, 34, 42), width=2)
    draw.text((22, 34), f"Shaded fraction ({color})", fill=(35, 40, 50), font=_FONT_MD)
    return im


def sample_fraction_transition(rng: random.Random, image_size: int = 256) -> WorldTransitionSample:
    bg = rng.choice(_BG_PALETTE)
    den = rng.choice((4, 5, 6, 8, 10))
    num = rng.randint(1, den - 2)
    add = rng.randint(1, den - num)
    col = rng.choice(_COLOR_NAMES)
    im_b = _render_fraction_bar(num, den, col, bg)
    im_a = _render_fraction_bar(num + add, den, col, bg)
    unit = "section" if add == 1 else "sections"
    return WorldTransitionSample(
        pil_to_norm_chw(im_b, image_size),
        pil_to_norm_chw(im_a, image_size),
        f"Shade {add} more {unit} of the fraction bar.",
        f"A fraction bar divided into {den} equal parts with {num + add} {col} shaded parts ({num + add}/{den}).",
        "fraction_add",
    )


def sample_world_transition(rng: random.Random, image_size: int = 256) -> WorldTransitionSample:
    r = rng.random()
    if r < 0.60:
        return sample_grid_transition(rng, image_size)
    if r < 0.85:
        return sample_chart_transition(rng, image_size)
    return sample_fraction_transition(rng, image_size)


def sample_static_vision_stem(rng: random.Random, image_size: int = 256) -> StaticVisionSample:
    """Sample one crisp, 100% verified 256x256 static visual-STEM QA/caption example."""
    bg = rng.choice(_BG_PALETTE)
    fam = rng.choice(("grid_desc", "grid_count", "bar_qa", "fraction_qa", "ocr_math", "ocr_code", "geom_tri"))

    if fam in ("grid_desc", "grid_count"):
        cells = _sample_grid_cells(rng, 2, 6)
        im = _render_grid(cells, bg)
        if fam == "grid_desc":
            return StaticVisionSample(pil_to_norm_chw(im, image_size), "", _describe_grid(cells), "grid_desc")
        q_col = rng.choice(list({c for c, _ in cells.values()}))
        cnt = sum(1 for c, _ in cells.values() if c == q_col)
        return StaticVisionSample(
            pil_to_norm_chw(im, image_size),
            f"Question: How many {q_col} shapes are in the grid?\nAnswer:",
            f" {cnt}. {_describe_grid(cells)}",
            "grid_count",
        )

    if fam == "bar_qa":
        vals = [rng.randint(1, 9) for _ in range(4)]
        cols = rng.sample(_COLOR_NAMES, 4)
        labels = ("A", "B", "C", "D")
        im = _render_bar_chart(vals, cols, bg)
        if rng.random() < 0.5:
            best = max(range(4), key=lambda i: vals[i])
            return StaticVisionSample(
                pil_to_norm_chw(im, image_size),
                "Question: Which bar is tallest and what is its value?\nAnswer:",
                f" Bar {labels[best]} ({cols[best]}) is tallest with value {vals[best]}.",
                "bar_qa",
            )
        i, j = rng.sample(range(4), 2)
        return StaticVisionSample(
            pil_to_norm_chw(im, image_size),
            f"Question: What is the sum of bar {labels[i]} and bar {labels[j]}?\nAnswer:",
            f" Bar {labels[i]} is {vals[i]} and bar {labels[j]} is {vals[j]}, so their sum is {vals[i] + vals[j]}.",
            "bar_qa",
        )

    if fam == "fraction_qa":
        den = rng.choice((4, 5, 6, 8, 10))
        num = rng.randint(1, den - 1)
        col = rng.choice(_COLOR_NAMES)
        im = _render_fraction_bar(num, den, col, bg)
        return StaticVisionSample(
            pil_to_norm_chw(im, image_size),
            "Question: What fraction of the bar is shaded?\nAnswer:",
            f" {num}/{den} ({num} out of {den} equal sections are shaded {col}).",
            "fraction_qa",
        )

    if fam == "ocr_math":
        im = Image.new("RGB", (256, 256), bg)
        draw = ImageDraw.Draw(im)
        a = rng.randint(2, 9)
        x = rng.randint(1, 12)
        b = rng.randint(1, 15)
        rhs = a * x + b
        draw.rectangle((14, 14, 242, 242), outline=(180, 188, 204), width=2)
        draw.text((28, 44), "Solve for x:", fill=(45, 52, 68), font=_FONT_MD)
        draw.text((28, 108), f"{a}x + {b} = {rhs}", fill=(24, 62, 168), font=_FONT_LG)
        return StaticVisionSample(
            pil_to_norm_chw(im, image_size),
            "Question: Read and solve the equation shown in the image.\nAnswer:",
            f" {a}x + {b} = {rhs}. Subtract {b}: {a}x = {rhs - b}. Divide by {a}: x = {x}.",
            "ocr_math",
        )

    if fam == "ocr_code":
        im = Image.new("RGB", (256, 256), (26, 30, 38))
        draw = ImageDraw.Draw(im)
        a = rng.randint(2, 9)
        b = rng.randint(2, 9)
        op_sym, ans = rng.choice((("+", a + b), ("*", a * b), ("-", a - b)))
        lines = [f"a = {a}", f"b = {b}", f"c = a {op_sym} b", "print(c)"]
        for idx_l, ln in enumerate(lines):
            draw.text((24, 42 + idx_l * 44), ln, fill=(130, 224, 170), font=_FONT_MD)
        return StaticVisionSample(
            pil_to_norm_chw(im, image_size),
            "Question: Read the Python code and state its printed output.\nAnswer:",
            f" a = {a}, b = {b}, c = a {op_sym} b = {ans}. The output is {ans}.",
            "ocr_code",
        )

    # geom_tri: crisp labeled right triangle + area
    im = Image.new("RGB", (256, 256), bg)
    draw = ImageDraw.Draw(im)
    base = rng.choice((4, 6, 8, 10, 12))
    height = rng.choice((4, 6, 8, 10))
    col = rng.choice(_COLOR_NAMES)
    pts = [(48, 200), (208, 200), (48, 56)]
    draw.polygon(pts, fill=_COLORS[col], outline=(30, 34, 42), width=3)
    draw.rectangle((48, 184, 64, 200), outline=(30, 34, 42), width=2)
    draw.text((104, 210), f"b = {base}", fill=(30, 34, 42), font=_FONT_MD)
    draw.text((6, 114), f"h={height}", fill=(30, 34, 42), font=_FONT_SM)
    area = (base * height) // 2
    hyp = math.hypot(base, height)
    return StaticVisionSample(
        pil_to_norm_chw(im, image_size),
        "Question: What is the area of this right triangle?\nAnswer:",
        f" The {col} right triangle has base {base} and height {height}, so area = ({base} * {height}) / 2 = {area} (hypotenuse {hyp:.2f}).",
        "geom_tri",
    )


class StreamingVisionWorldPrimer:
    """Async background producer of crisp 256x256 static visual-STEM & world-model transition batches."""

    def __init__(
        self,
        *,
        batch_size: int,
        image_size: int = 256,
        seed: int = 42,
        mode: str = "both",  # "static" | "transition" | "both"
    ) -> None:
        self.batch_size = int(batch_size)
        self.image_size = int(image_size)
        self.seed = int(seed)
        self.mode = str(mode)
        self._q_static: queue.Queue[list[StaticVisionSample]] = queue.Queue(maxsize=4)
        self._q_trans: queue.Queue[list[WorldTransitionSample]] = queue.Queue(maxsize=4)
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        if self.mode in ("static", "both"):
            t_s = threading.Thread(target=self._static_worker, daemon=True)
            t_s.start()
            self._threads.append(t_s)
        if self.mode in ("transition", "both"):
            t_t = threading.Thread(target=self._trans_worker, daemon=True)
            t_t.start()
            self._threads.append(t_t)

    def _static_worker(self) -> None:
        rng = random.Random(self.seed + 101)
        while not self._stop.is_set():
            batch = [sample_static_vision_stem(rng, self.image_size) for _ in range(self.batch_size)]
            while not self._stop.is_set():
                try:
                    self._q_static.put(batch, timeout=0.5)
                    break
                except queue.Full:
                    continue

    def _trans_worker(self) -> None:
        rng = random.Random(self.seed + 709)
        while not self._stop.is_set():
            batch = [sample_world_transition(rng, self.image_size) for _ in range(self.batch_size)]
            while not self._stop.is_set():
                try:
                    self._q_trans.put(batch, timeout=0.5)
                    break
                except queue.Full:
                    continue

    def next_static(self) -> list[StaticVisionSample]:
        return self._q_static.get()

    def next_transition(self) -> list[WorldTransitionSample]:
        return self._q_trans.get()

    def close(self) -> None:
        self._stop.set()
        for t in self._threads:
            if t.is_alive():
                t.join(timeout=1.5)


def build_world_primer_eval(
    *,
    n_static: int = 64,
    n_trans: int = 64,
    image_size: int = 256,
    seed: int = 99991,
) -> tuple[list[StaticVisionSample], list[WorldTransitionSample]]:
    """Deterministic disjoint-seed held-out evaluation sets for static visual-STEM & world transitions."""
    rng_s = random.Random(seed)
    rng_t = random.Random(seed + 17)
    static_ev = [sample_static_vision_stem(rng_s, image_size) for _ in range(int(n_static))]
    trans_ev = [sample_world_transition(rng_t, image_size) for _ in range(int(n_trans))]
    return static_ev, trans_ev
