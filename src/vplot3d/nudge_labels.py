"""Drag figure labels into place, with their TYPESET footprint drawn.

Why this exists: hand-editing ``xytext`` does not converge, for two reasons
that are both invisible in the matplotlib window.

1. One ``xytext`` unit is the raw font size -- about 28 px on the ~1950 px
   canvas, i.e. ONE AND A HALF MILLIMETRES on the printed figure. A hand
   edit of half a unit is a sub-millimetre change that costs a full re-run
   to look at, which is why nudging by eye feels like nothing happens.
2. matplotlib draws the RAW string at 20 pt, but the LaTeX pipeline
   typesets it at ``FONTSIZE_TEX`` px -- so on screen every label is drawn
   at roughly a third of the area it will really occupy. A placement that
   looks clear in the window can be a solid collision in the PDF.

This tool draws the box the audit actually uses -- the estimated FINAL
typeset extent -- around every label, lets you drag it, colours it red
while it collides with anything, and prints the resulting ``xytext`` to
paste back. ``s`` also writes the moved offsets into the figure script
(``--no-write`` turns that off), so a later run of the script reproduces the
saved figure.

    python -m vplot3d.nudge_labels my_figure   # from the folder of my_figure.py
    python -m vplot3d.nudge_labels path/to/my_figure.py

    drag   move the label under the cursor (the 3D view is locked, so what
           you place is what gets saved)
    s      SAVE the figure exactly as placed -- no audit, no veto -- and
           write the moved xytext values into the figure script
    r      reset that label to its scripted xytext
    d      dump every changed xytext, paste-ready
    l      list all labels with their index and anchor
    h      hide/show the typeset boxes

The colouring is not a second opinion: it calls ``figure_audit``'s own
``_hits`` against ``figure_audit``'s own obstacles, so a label that is grey
here is a label the audit passes. But that box is an ESTIMATE and errs
wide, so it can call an overlap you cannot see in the PDF. Where your eye
disagrees with it, your eye wins -- which is what ``s`` is for: it writes
the same PDF/SVG/PNG the figure script writes, from the positions you set,
with no collision veto. ``d`` still prints the numbers, for making a
placement permanent in the figure script itself.
"""

import argparse
import importlib
import re
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.transforms import IdentityTransform

from vplot3d import figure_audit as FA

PAD_PX = 3.0  # same clearance the audit uses
C_FREE, C_BAD = "0.55", "crimson"


def _labels(ax):
    """The 3D-anchored text artists, in creation order."""
    return [t for t in ax.texts
            if getattr(t, "_verts3d", None) is not None and t.get_text()]


def _prove(name, labels, start_xy):
    """Read the moved labels' coordinates back OUT of the file just written.

    A viewer showing a stale copy is indistinguishable from a save that did
    nothing -- both show the old figure while the terminal claims success.
    These coordinates come from the SVG the pipeline produced, so they are
    evidence about the file rather than about what is in memory.
    """
    import re

    svg_path = Path(f"{name}_tex.svg")
    if not svg_path.exists():
        return
    svg = svg_path.read_text(encoding="utf-8", errors="replace")
    for i, t in enumerate(labels):
        if np.allclose(t.get_position(), start_xy[i], atol=5e-3):
            continue
        # the artist stores escaped dollars; the SVG carries raw LaTeX
        lit = re.escape(FA._unescape(t.get_text()))
        m = re.search(r'<text[^>]*\sx="([-\d.]+)"\s+y="([-\d.]+)"[^>]*>'
                      + lit + r'</text>', svg)
        if m:
            print(f"    in the saved file: #{i} {FA._unescape(t.get_text())}"
                  f" at x={float(m.group(1)):.0f} y={float(m.group(2)):.0f}")


_TUPLE = re.compile(r"\(\s*(-?\d+(?:\.\d*)?)\s*,\s*(-?\d+(?:\.\d*)?)\s*\)")


def write_back(script, moves):
    """Patch the moved labels' ``xytext`` literals in the figure script.

    ``moves`` holds (index, label LaTeX, old xy, new xy). A label's old
    offset is found as a literal ``(x, y)`` tuple in the source whose values
    match it; if several do, only those within three lines of the label's
    own string literal count. A label whose offset is computed in code, or
    still ambiguous, is reported for a hand edit rather than guessed.
    Returns the moves that were patched.
    """
    src = script.read_text(encoding="utf-8")
    line_of = np.cumsum([0] + [len(l) for l in src.splitlines(keepends=True)])
    lineno = lambda pos: int(np.searchsorted(line_of, pos, side="right"))
    tuples = [(m, np.array([float(m.group(1)), float(m.group(2))]))
              for m in _TUPLE.finditer(src)]
    edits, done, taken = [], [], set()
    for i, text, old, new in moves:
        hits = [m for m, v in tuples
                if np.allclose(v, old, atol=5e-3) and m.start() not in taken]
        if len(hits) > 1:
            near = {lineno(k.start()) for k in re.finditer(re.escape(text), src)}
            hits = [m for m in hits
                    if any(abs(lineno(m.start()) - n) <= 3 for n in near)]
        if len(hits) != 1:
            why = "not found as a literal" if not hits else f"{len(hits)} candidates"
            print(f"    #{i} {text}: {why} -- set xytext=({new[0]:.2f}, "
                  f"{new[1]:.2f}) by hand")
            continue
        m = hits[0]
        taken.add(m.start())
        edits.append((m.start(), m.end(), f"({new[0]:.2f}, {new[1]:.2f})"))
        done.append((i, text, lineno(m.start())))
    for a, b, rep in sorted(edits, reverse=True):
        src = src[:a] + rep + src[b:]
    if edits:
        script.write_text(src, encoding="utf-8")
    for i, text, ln in done:
        print(f"    #{i} {text}: written to {script.name}:{ln}")
    return [mv for mv in moves if any(mv[0] == d[0] for d in done)]


def main(name, write=True):
    # Accept a module name (run from its folder) or a path to the .py file.
    target = Path(name)
    if target.suffix == ".py" or target.parent != Path("."):
        sys.path.insert(0, str(target.resolve().parent))
        name = target.stem
    else:
        sys.path.insert(0, str(Path.cwd()))
    mod = importlib.import_module(name)
    script = Path(mod.__file__).resolve()
    import vplot3d.vplot3d as _v

    ax, fig = mod.ax, mod.fig
    typeset_pt = getattr(mod, "FONTSIZE_TEX", FA.FONTSIZE_TYPESET_PT)
    macros = getattr(mod, "MACROS", None)

    # Reproduce the save-time geometry before measuring anything, exactly as
    # audit_labels does -- otherwise every box is off by the zoom factor.
    ax.set_box_aspect([1, 1, 1], zoom=_v.PLOT_ZOOM)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.canvas.draw()
    w_ref, h_ref = fig.get_size_inches() * fig.dpi

    labels = _labels(ax)
    base_fs = [t.get_fontsize() for t in labels]
    start_xy = [np.array(t.get_position(), float) for t in labels]
    widths = FA._measured(ax, macros, typeset_pt)
    if macros is not None and widths is None:
        print("  note: xelatex width measurement unavailable; using estimates")

    # The window will not be the save-time canvas size, and the label boxes,
    # the xytext offsets and the marker clearance discs are all ABSOLUTE
    # pixel quantities while the drawing scales with the window. Scaling
    # them by the width ratio keeps the on-screen geometry similar to the
    # saved one, so the collision verdict is the same at any window size.
    def scale():
        return fig.get_size_inches()[0] * fig.dpi / w_ref

    def boxes():
        s = scale()
        for t, f0 in zip(labels, base_fs):
            t.set_fontsize(f0 * s)
        # widths maps text -> (width, height, depth) in pt; all three scale.
        w = ({k: tuple(c * s for c in v) for k, v in widths.items()}
             if widths else None)
        return FA._label_boxes(ax, fig, typeset_pt * s, w)

    obstacle_cache = {}

    def obstacles():
        s = scale()
        if obstacle_cache.get("scale") != s:  # the view is locked; only the
            obstacle_cache.clear()            # window size can move these
            obstacle_cache["scale"] = s
            obstacle_cache["obs"] = FA._obstacles(ax, scale=s)
        return obstacle_cache["obs"]

    rects = {}
    for t in labels:
        r = Rectangle((0, 0), 0, 0, transform=IdentityTransform(),
                      facecolor="none", edgecolor=C_FREE, linewidth=0.6,
                      zorder=1000)
        fig.add_artist(r)
        rects[t] = r

    def refresh(draw=True):
        bxs, obs, pad = boxes(), obstacles(), PAD_PX * scale()
        for i, (_, t, box) in enumerate(bxs):
            bad = FA._hits(box, bxs[:i] + bxs[i + 1:], obs, pad)
            r = rects[t]
            r.set_bounds(box[0], box[1], box[2] - box[0], box[3] - box[1])
            r.set_edgecolor(C_BAD if bad else C_FREE)
            r.set_linewidth(1.4 if bad else 0.6)
        if draw:
            fig.canvas.draw_idle()

    def pick(event):
        """Label whose typeset box is under the cursor (smallest wins)."""
        if event.x is None:
            return None
        under = [((box[2] - box[0]) * (box[3] - box[1]), t)
                 for _, t, box in boxes()
                 if box[0] <= event.x <= box[2] and box[1] <= event.y <= box[3]]
        return min(under, key=lambda p: p[0])[1] if under else None

    drag = {}

    def on_press(event):
        t = pick(event)
        if t is None or event.button != 1:
            return
        i = labels.index(t)
        x, y = t.get_position()
        print(f"> #{i} {FA._unescape(t.get_text())}  xytext=({x:+.2f}, {y:+.2f})")
        drag.update(t=t, x0=event.x, y0=event.y,
                    start=np.array(t.get_position(), float))
        # Blit: 0.14 s per full redraw is too slow to drag against, so the
        # scene is frozen once and only the moving label is redrawn.
        t.set_animated(True)
        rects[t].set_animated(True)
        fig.canvas.draw()
        drag["bg"] = fig.canvas.copy_from_bbox(fig.bbox)
        _blit()

    def _blit():
        t = drag["t"]
        fig.canvas.restore_region(drag["bg"])
        ax.draw_artist(t)
        fig.draw_artist(rects[t])
        fig.canvas.blit(fig.bbox)

    def on_motion(event):
        if not drag or event.x is None:
            return
        t = drag["t"]
        px = t.get_fontsize() * fig.dpi / 72.0  # px per xytext unit
        t.set_position(tuple(drag["start"]
                             + np.array([event.x - drag["x0"],
                                         event.y - drag["y0"]]) / px))
        bxs, pad = boxes(), PAD_PX * scale()
        i, box = next((i, b) for i, (_, a, b) in enumerate(bxs) if a is t)
        bad = FA._hits(box, bxs[:i] + bxs[i + 1:], obstacles(), pad)
        r = rects[t]
        r.set_bounds(box[0], box[1], box[2] - box[0], box[3] - box[1])
        r.set_edgecolor(C_BAD if bad else C_FREE)
        r.set_linewidth(1.4 if bad else 0.6)
        _blit()

    def on_release(event):
        if not drag:
            return
        t = drag["t"]
        t.set_animated(False)
        rects[t].set_animated(False)
        drag.clear()
        x, y = t.get_position()
        print(f"    -> xytext=({x:+.2f}, {y:+.2f})")
        refresh()

    def save():
        """Render the figure EXACTLY as placed -- no audit, no veto.

        The audit's boxes are an estimate; where you can see the label is
        clear in the PDF, your placement wins. This writes the same files
        the figure script writes, so a drag can be the last step of the
        loop rather than a detour through pasting numbers.
        """
        from vplot3d import save_svg_tex
        from vplot3d.panel_tools import crop_pdf, enter_figures_dir, pdf_to_svg

        enter_figures_dir(script.parent)  # same output folder as the figure script

        for r in rects.values():          # overlay boxes must not be saved
            r.set_visible(False)
        for t, f0 in zip(labels, base_fs):
            t.set_fontsize(f0)            # undo the on-screen window scaling
        w_now, h_now = fig.get_size_inches()
        fig.set_size_inches(w_ref / fig.dpi, h_ref / fig.dpi)
        plt.figure(fig.number)            # save_svg_tex works on the current figure
        try:
            save_svg_tex(name, macro_file_path=macros, fontsize=typeset_pt,
                         baselineskip=getattr(mod, "BASELINESKIP_TEX",
                                              typeset_pt + 2),
                         png=True, png_dpi=200)
            w, _ = crop_pdf(f"{name}.pdf")
            if target_cm:
                print(f"> At width={target_cm}cm the labels print at "
                      f"{typeset_pt * target_cm / w:.1f} pt")
            pdf_to_svg(name)
            # Say WHICH file, absolutely, with its size and mtime: the files
            # land in <script folder>/figures, not necessarily where the figure
            # is being looked at, and a stale viewer is indistinguishable from
            # a save that did nothing.
            print(f"> saved, with the labels exactly as placed:")
            for ext in (".pdf", ".svg", ".png"):
                f = Path(f"{name}{ext}").resolve()
                if f.exists():
                    st = f.stat()
                    when = datetime.fromtimestamp(st.st_mtime).strftime("%H:%M:%S")
                    print(f"    {f}  ({st.st_size / 1024:.0f} kB, written {when})")
            _prove(name, labels, start_xy)
            if write:
                # Keep the script in step with the saved figure: without this
                # the next run of the script silently undoes every drag.
                moves = [(i, FA._unescape(t.get_text()), start_xy[i].copy(),
                          np.array(t.get_position(), float))
                         for i, t in enumerate(labels)
                         if not np.allclose(t.get_position(), start_xy[i], atol=5e-3)]
                if moves:
                    print(f"> writing the new offsets into {script.name}:")
                    for i, _, _, new in write_back(script, moves):
                        start_xy[i] = new.round(2)
        except SystemExit as exc:
            # panel_tools exits on a locked PDF / missing tool; in a GUI
            # callback that must not take the window down with it.
            print(f"SAVE FAILED: {exc}")
        finally:
            fig.set_size_inches(w_now, h_now)
            for r in rects.values():
                r.set_visible(True)
            refresh()
        dump()

    def on_key(event):
        if event.key == "s":
            save()
        elif event.key == "d":
            dump()
        elif event.key == "l":
            listing()
        elif event.key == "h":
            for r in rects.values():
                r.set_visible(not r.get_visible())
            fig.canvas.draw_idle()
        elif event.key == "r":
            t = pick(event)
            if t is not None:
                t.set_position(tuple(start_xy[labels.index(t)]))
                refresh()

    def dump():
        changed = [(i, t) for i, t in enumerate(labels)
                   if not np.allclose(t.get_position(), start_xy[i], atol=5e-3)]
        if not changed:
            print("> nothing moved yet")
            return
        print(f"> changed labels -- paste into {name}.py:")
        for i, t in changed:
            x, y = t.get_position()
            x0, y0 = start_xy[i]
            print(f"    #{i:<3} {FA._unescape(t.get_text()):<12} "
                  f"xytext=({x:+.2f}, {y:+.2f})    was ({x0:+.2f}, {y0:+.2f})")

    def listing():
        print(f"> {len(labels)} labels (duplicate names are told apart by "
              "index and anchor):")
        for i, t in enumerate(labels):
            x, y, z = t._verts3d
            print(f"    #{i:<3} {FA._unescape(t.get_text()):<12} "
                  f"anchor=({x:7.1f},{y:7.1f},{z:7.1f})")

    # Report the knob's real size, in the unit that matters: millimetres on
    # the printed figure. The crop removes the margins, so the printed width
    # maps onto the INK hull, not the canvas.
    target_cm = getattr(mod, "TARGET_CM", None)
    unit_px = _v.FONTSIZE_RAW * fig.dpi / 72.0
    x0, _, x1, _ = FA.content_bbox(ax, fig, typeset_pt, macros)
    ink_px = (x1 - x0) * w_ref
    msg = f"> one xytext unit = {unit_px:.1f} px = {100 * unit_px / ink_px:.2f}% "
    if target_cm:
        msg += f"of the figure width = {10 * target_cm * unit_px / ink_px:.2f} mm printed"
    print(msg)
    print("> drag a box to move its label; keys: s SAVE the figure as placed"
          "  r reset  d dump  l list  h hide boxes")

    ax.disable_mouse_rotation()  # the saved view is fixed; keep them in sync
    for key, binds in list(plt.rcParams.items()):
        if key.startswith("keymap."):
            plt.rcParams[key] = [b for b in binds
                                 if b not in ("r", "d", "l", "h", "s")]
    for evt, cb in (("button_press_event", on_press),
                    ("motion_notify_event", on_motion),
                    ("button_release_event", on_release),
                    ("key_press_event", on_key),
                    ("resize_event", lambda e: refresh())):
        fig.canvas.mpl_connect(evt, cb)

    refresh()
    # Note "qtagg"/"tkagg" ARE interactive -- only the bare renderers are not.
    if plt.get_backend().lower() in ("agg", "pdf", "ps", "svg", "cairo",
                                     "pgf", "template"):
        sys.exit(f"backend {plt.get_backend()} is non-interactive -- "
                 "install PyQt/tk or set MPLBACKEND")
    plt.show()
    dump()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("module", help="figure script: module name (run from its "
                   "folder) or path to the .py file")
    p.add_argument("--no-write", action="store_true",
                   help="s saves the figure only, leaving the script untouched")
    a = p.parse_args()
    main(a.module, write=not a.no_write)
