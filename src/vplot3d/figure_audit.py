"""Deterministic label-collision audit for vplot3d figures.

Why this exists: label placement by eyeballing the rendered PDF does not
converge -- every edit risks a new collision that a reviewer (human or model)
has to SEE. This module makes collisions a computed property of the figure
instead: after a panel is drawn, ``audit_labels`` projects every text label's
estimated typeset bounding box and every line/arrow into display coordinates,
reports each overlap, and prints the ``xytext`` shift that clears it.

Workflow (also for future edits): run the figure script; if the audit prints
collisions, apply the suggested ``xytext +=`` deltas to the named labels and
re-run until every panel reports OK. The script exits non-zero while any
collision remains, so a clean run IS the proof of a clean figure.

The audit measures the FINAL typeset size, not matplotlib's raw string: the
LaTeX pipeline replaces each raw string (e.g. ``$\\vvw$``) by its typeset form
(``v_w``), whose width is estimated from a macro table at the pipeline's
26 pt font. Anchors reproduce Annotation3D: projected xyz + xytext offset in
raw-font-size units, left-aligned at the baseline.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

BS = chr(92)
NL = chr(10)
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Line3DCollection

FONTSIZE_TYPESET_PT = 26.0  # vplot3d save_svg_tex default (config fontsize)
# Inkscape converts the 1000 px SVG to a 750 pt PDF (96 -> 72 dpi), but the
# typeset labels are ABSOLUTE (fontsize pt in the wrapper): in SVG-pixel
# units every label is 4/3 larger than its pt value. Verified against the
# emitted .pdf_tex (MediaBox 750 pt for a 1000 px canvas).
PX_PER_PT = 96.0 / 72.0
ASCENT, DESCENT = 0.75, 0.30  # em, subscripts included (fallback only)
CHAR_EM = 0.50  # average math-italic advance width per estimated char
#: Where the typeset label's TOP sits, in raw-font-size units above the raw
#: text's baseline. Calibrated against the rasterised output, not derived:
#: labels were moved one at a time, the 200-dpi PNGs diffed to isolate each
#: label's real ink, and its true bbox compared with the predicted one. The
#: old value of 0.8 (the raw text's own ascent) put every box ~12 display px
#: BELOW the ink, half a label height -- which invented collisions with
#: whatever sat underneath and missed the ones above.
ANCHOR_EM = 1.23

#: raw label -> what the LaTeX pipeline will actually typeset (for width).
_MACROS = [
    (r"\\textbf\{([^}]*)\}", r"\1"),
    (r"\\v(vw|vk|va|Fa|Fg|Ft)", "xx"),  # bold vector + subscript ~ 2 chars
    (r"\\vvkt", "xxx"),  # bold v + two-letter subscript
    (r"\\v(ephi|ebeta|echi|en|er)", "xx"),  # bold e + subscript
    (r"\\v(xb|yb|zb)", "xx"),  # body-frame basis vector
    (r"\\(va|vw|vk|xw|yw|zw)", "xx"),  # italic letter + subscript
    (r"\\vkt", "xxx"),
    (r"\\chidotgc", "xxx"),  # dotted chi + gc subscript
    (r"\\chidotturn", "xxxxx"),  # dotted chi + turn subscript
    (r"\\chidot", "xx"),
    (r"\\vOmC", "xx"),  # bold Omega + C subscript
    (r"\\an", "xx"),
    (r"\\beta", "b"),
    (r"\\chi", "x"),
    (r"\\approx", "xxx"),  # relation + math spacing
    (r"\\LoD", "G"),
    (r"\\const", "const."),
    (r"\\cos", "cos"),
    (r"\\gamma", "g"),
    (r"\\phi", "f"),
    (r"\\circ", "o"),
    (r"\\otimes", "O"),
    (r"\\,", ""),
    (r"\\[A-Za-z]+", "xx"),  # unknown macro: assume ~2 chars
    (r"[${}^_]", ""),
]


_WIDTH_CACHE = {}


def _unescape(text):
    """Annotation3D stores labels with escaped dollars; LaTeX wants raw."""
    return text.replace(BS + '$', '$')


def measure_typeset_boxes(texts, macro_file, fontsize_px):
    """Exact typeset (width, height, depth) per label, in pt.

    Runs xelatex ``\\settowidth`` / ``\\settoheight`` / ``\\settodepth`` over
    the actual macro file, so the audit and the content crop use the box the
    pipeline will really produce instead of per-character estimates.

    Measuring the HEIGHT and DEPTH matters as much as the width: a fixed
    ascent+descent allowance charges every label for a descender it may not
    have -- ``\\vzb`` is an x-height letter with a small subscript and is
    barely half as tall as ``\\phi`` -- and those phantom bands are what
    make the audit report collisions you cannot see in the PDF.

    Falls back to None (caller keeps the estimate) if xelatex is unavailable.
    """
    import re
    import subprocess

    texts = sorted(set(texts))
    key = (tuple(texts), str(macro_file), fontsize_px)
    if key in _WIDTH_CACHE:
        return _WIDTH_CACHE[key]
    macro = Path(macro_file).resolve().as_posix()
    lines = [
        BS + 'documentclass{article}',
        BS + 'usepackage{amsmath}',
        BS + 'input{' + macro + '}',
        BS + 'newlength' + BS + 'lblw',
        BS + 'begin{document}',
    ]
    for i, t in enumerate(texts):
        fs = f'{BS}fontsize{{{fontsize_px}}}{{{fontsize_px}}}{BS}selectfont '
        for tag, cmd in (('W', 'settowidth'), ('H', 'settoheight'),
                         ('D', 'settodepth')):
            lines.append(f'{BS}{cmd}{{{BS}lblw}}{{{fs}{_unescape(t)}}}')
            lines.append(f'{BS}typeout{{LBL{tag} {i} {BS}the{BS}lblw}}')
    lines.append(BS + 'end{document}')
    tmp = Path('audit_measure_tmp.tex')
    tmp.write_text(NL.join(lines), encoding='utf-8')
    try:
        subprocess.run(['xelatex', '-interaction=batchmode', tmp.name],
                       check=False, capture_output=True)
        log = tmp.with_suffix('.log').read_text(encoding='utf-8', errors='replace')
    except OSError:
        return None
    finally:
        for ext in ('.tex', '.aux', '.log', '.pdf'):
            tmp.with_suffix(ext).unlink(missing_ok=True)
    parts = {}
    for m in re.finditer(r'LBL([WHD]) (\d+) ([-\d.]+)pt', log):
        parts.setdefault(texts[int(m.group(2))], {})[m.group(1)] = \
            float(m.group(3))
    boxes = {t: (p['W'], p['H'], p['D']) for t, p in parts.items()
             if {'W', 'H', 'D'} <= set(p)}
    if len(boxes) != len(texts):
        return None
    _WIDTH_CACHE[key] = boxes
    return boxes


def _est_chars(s: str) -> float:
    for pattern, repl in _MACROS:
        s = re.sub(pattern, repl, s)
    return max(len(s.replace(" ", "")), 1) + 0.4 * s.count(" ")


def _project(ax, pts3):
    """(n,3) world points -> (n,2) display pixels."""
    pts3 = np.atleast_2d(np.asarray(pts3, float))
    x, y, _ = proj3d.proj_transform(pts3[:, 0], pts3[:, 1], pts3[:, 2],
                                    ax.get_proj())
    return ax.transData.transform(np.column_stack([x, y]))


def _sample(chain, step=3.0):
    """Densify a (n,2) display-pixel polyline to ~step-px spacing."""
    out = [chain[:1]]
    for a, b in zip(chain[:-1], chain[1:]):
        n = max(int(np.linalg.norm(b - a) / step), 1)
        out.append(np.linspace(a, b, n + 1)[1:])
    return np.vstack(out)


def _label_boxes(ax, fig, typeset_pt, widths=None):
    """[(text, artist, (x0, y0, x1, y1))] in display px, estimated typeset."""
    dpi_scale = fig.dpi / 72.0
    fs_fin = typeset_pt * PX_PER_PT * dpi_scale
    boxes = []
    for t in ax.texts:
        if getattr(t, "_verts3d", None) is None or not t.get_text():
            continue
        anchor = _project(ax, [t._verts3d])[0]
        raw_px = t.get_fontsize() * dpi_scale
        off = np.asarray(t.get_position(), float) * raw_px
        x0, y0 = anchor + off  # left edge, raw-text baseline
        measured = (widths or {}).get(t.get_text())
        if measured is not None:
            w_pt, h_pt, d_pt = measured  # exact typeset box
            w = w_pt * PX_PER_PT * dpi_scale
            tall = (h_pt + d_pt) * PX_PER_PT * dpi_scale
        else:
            w = _est_chars(t.get_text()) * CHAR_EM * fs_fin
            tall = (ASCENT + DESCENT) * fs_fin
        # Inkscape's pdf_tex anchors every label [lt]: the typeset text
        # HANGS from a point ANCHOR_EM above the raw text's baseline, so the
        # box runs DOWN from there by the label's own height + depth.
        top = y0 + ANCHOR_EM * raw_px
        boxes.append((t.get_text(), t, (x0, top - tall, x0 + w, top)))
    return boxes


#: Artists fainter than this cannot hide a label sitting on top of them
#: (e.g. the kite's 0.25-alpha bridle hairlines), so they are not obstacles.
ALPHA_VISIBLE = 0.35


def _obstacles(ax, scale=1.0):
    """[(name, (n,2) display points)] for every line-like artist.

    ``scale`` rescales the marker-head clearance discs, which are absolute
    pixel sizes: pass the ratio of the current canvas width to the
    save-time one when measuring on a resized (e.g. interactive) canvas.
    """
    obs = []
    for line in ax.lines:
        if (line.get_alpha() or 1.0) < ALPHA_VISIBLE:
            continue
        data = np.column_stack(line.get_data_3d())
        # NaNs mark the invisible parts of a masked polyline; they carry no
        # ink and would make the segment sampler divide by NaN.
        data = data[np.isfinite(data).all(axis=1)]
        if not len(data):
            continue
        pts = _sample(_project(ax, data))
        gid = line.get_gid() or "line"
        # vplot3d adds arrow/arc heads as SVG markers AFTER matplotlib, so
        # the tip needs a clearance disc the shaft data does not carry.
        if gid.startswith(("vector", "arc")):
            tip = pts[-1]
            r = scale * (12.0 if gid.startswith("vector") else 7.0)
            ring = tip + r * np.column_stack(
                [np.cos(t := np.linspace(0, 2 * np.pi, 9)), np.sin(t)])
            pts = np.vstack([pts, ring])
        obs.append((gid, pts))
    for coll in ax.collections:
        if isinstance(coll, Line3DCollection):
            if (coll.get_alpha() or 1.0) < ALPHA_VISIBLE:
                continue
            for seg in coll._segments3d:
                obs.append(("kite", _sample(_project(ax, np.asarray(seg)))))
    return obs


def _hits(box, boxes, obstacles, pad):
    x0, y0, x1, y1 = box
    names = [
        f"label '{txt}'" for txt, _, other in boxes
        if not (x1 + pad < other[0] or other[2] + pad < x0
                or y1 + pad < other[1] or other[3] + pad < y0)
    ]
    for name, pts in obstacles:
        inside = ((pts[:, 0] > x0 - pad) & (pts[:, 0] < x1 + pad)
                  & (pts[:, 1] > y0 - pad) & (pts[:, 1] < y1 + pad))
        if inside.any():
            names.append(name)
    return names


def _suggest(box, others, obstacles, pad, step_px):
    """Smallest xytext shift (raw-fontsize units) that clears everything."""
    for radius in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
        for ang in np.linspace(0, 2 * np.pi, 16, endpoint=False):
            d = radius * step_px * np.array([np.cos(ang), np.sin(ang)])
            moved = (box[0] + d[0], box[1] + d[1], box[2] + d[0], box[3] + d[1])
            if not _hits(moved, others, obstacles, pad):
                return radius * np.array([np.cos(ang), np.sin(ang)])
    return None


def content_bbox(ax, fig, typeset_pt=FONTSIZE_TYPESET_PT, macro_file=None):
    """Fraction-of-canvas hull of ALL content (x0, y0, x1, y1), y from bottom.

    Everything the audit sees -- lines, arrow-tip discs, kite segments and
    the estimated typeset label boxes -- so a crop at these fractions is
    guaranteed to keep every artist. Assumes the save-time transforms are
    already applied (call after audit_labels).
    """
    xs, ys = [], []
    for _, pts in _obstacles(ax):
        xs.append(pts[:, 0]); ys.append(pts[:, 1])
    widths = _measured(ax, macro_file, typeset_pt)
    for _, _, (x0, y0, x1, y1) in _label_boxes(ax, fig, typeset_pt, widths):
        xs.append(np.array([x0, x1])); ys.append(np.array([y0, y1]))
    xs, ys = np.concatenate(xs), np.concatenate(ys)
    w, h = fig.get_size_inches() * fig.dpi
    return (xs.min() / w, ys.min() / h, xs.max() / w, ys.max() / h)


def _measured(ax, macro_file, typeset_pt):
    if macro_file is None:
        return None
    texts = [t.get_text() for t in ax.texts
             if getattr(t, '_verts3d', None) is not None and t.get_text()]
    return measure_typeset_boxes(texts, macro_file, typeset_pt)


def audit_labels(ax, fig, name, pad=3.0, typeset_pt=FONTSIZE_TYPESET_PT,
                 macro_file=None, accept=()):
    """Print the collision report for one panel; return the collision count.

    ``accept`` lists labels (in their un-escaped form, e.g. ``r"$\\vzb$"``)
    whose remaining overlap has been judged acceptable by eye -- typically a
    label crossing only thin arrow shafts, where no ink is actually hidden.
    They are still reported, as ACCEPTED, so the exemption stays visible in
    every run; they just do not count towards the returned total. This is
    the ONLY sanctioned way to end with a non-empty report: never drop the
    audit call to make a script pass.
    """
    # Reproduce save_svg's geometry BEFORE measuring: vplot3d applies the
    # zoom and strips the margins at save time, and without them the audit
    # scale is off by ~1.8x (verified against the emitted SVG: 22.3 px per
    # data unit at 1000 px, typeset font 26 px -> one character is a full
    # data unit -- labels are big, which is why collisions are so easy).
    import vplot3d.vplot3d as _v

    ax.set_box_aspect([1, 1, 1], zoom=_v.PLOT_ZOOM)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.canvas.draw()
    widths = _measured(ax, macro_file, typeset_pt)
    if macro_file is not None and widths is None:
        print(f'  note: xelatex width measurement unavailable; using estimates')
    boxes = _label_boxes(ax, fig, typeset_pt, widths)
    obstacles = _obstacles(ax)
    step_px = 20.0 * fig.dpi / 72.0  # one xytext unit (raw fontsize 20 pt)
    n_bad = 0
    for i, (txt, t, box) in enumerate(boxes):
        others = boxes[:i] + boxes[i + 1:]
        hit = _hits(box, others, obstacles, pad)
        if not hit:
            continue
        with_what = ', '.join(sorted(set(hit)))
        if _unescape(txt) in accept:
            print(f"  ACCEPTED '{txt}' overlaps {with_what} (allowed by the "
                  f"figure script)")
            continue
        n_bad += 1
        fix = _suggest(box, others, obstacles, pad, step_px)
        fix_txt = (f"try xytext += ({fix[0]:+.2f}, {fix[1]:+.2f})"
                   if fix is not None else "no nearby free spot; move xyz")
        print(f"  COLLISION '{txt}' with {with_what} -> {fix_txt}")
    status = "OK" if n_bad == 0 else f"{n_bad} collision(s)"
    print(f"LABEL AUDIT {name}: {status} ({len(boxes)} labels checked)")
    return n_bad
