"""PDF post-processing for vplot3d figures.

Choose the output folder, crop a typeset figure to its ink (Ghostscript bbox
+ xelatex viewport -- no perl, so it works in a plain venv shell) and
convert it to SVG.
"""

import os
import re
import shutil
import subprocess
import sys
import zlib
from pathlib import Path

BS = chr(92)  # single backslash for building LaTeX snippets
NL = chr(10)

def enter_figures_dir(base=None):
    """chdir into ``<base>/figures`` (creating it) and return it.

    ``base`` defaults to the folder of the running script, so a figure lands
    next to the script that drew it whatever CWD it was launched from.
    vplot3d's ``save_svg_tex`` and the crop helpers write relative names into
    the CWD, so one call at the top of ``__main__`` decides where every
    PDF/SVG/PNG goes.
    """
    if base is None:
        import inspect
        caller = inspect.stack()[1].filename
        base = (Path(caller).resolve().parent if Path(caller).is_file()
                else Path.cwd())
    out = Path(base) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(out)
    return out


def page_size_cm(pdf_path):
    """(width, height) of the PDF page in cm, via pdfinfo-free regex."""
    pattern = (rb'/MediaBox' +
               rb'\s*\[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)')
    raw = Path(pdf_path).read_bytes()
    m = re.search(pattern, raw)
    if m is None:
        for sm in re.finditer(rb'stream' + rb'\r?\n', raw):
            chunk = raw[sm.end():raw.find(b'endstream', sm.end())]
            try:
                m = re.search(pattern, zlib.decompress(chunk))
            except zlib.error:
                continue
            if m:
                break
    x0, y0, x1, y1 = map(float, m.groups())
    pt_to_cm = 2.54 / 72.0
    return (x1 - x0) * pt_to_cm, (y1 - y0) * pt_to_cm


def run_tool(cmd):
    """Run an external tool; on failure exit with ITS output, not a traceback."""
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode:
        tail = (proc.stdout + proc.stderr)[-600:]
        sys.exit(f"{cmd[0]} failed (exit {proc.returncode}):{NL}{tail}")


def replace_file(src, dst):
    """Move src onto dst; a locked dst (open PDF viewer) gets a clear message."""
    try:
        shutil.move(src, dst)
    except PermissionError:
        sys.exit(f"{dst} is locked -- close it in your PDF viewer and re-run.")


def gs_bbox_pt(pdf_path):
    """Ink bounding box (x0, y0, x1, y1) in pt, via Ghostscript's bbox device.

    Uses MiKTeX's own ``mgs`` (falls back to a system Ghostscript).
    """
    last_err = None
    for gs in ("mgs", "gswin64c", "gs"):
        try:
            proc = subprocess.run(
                [gs, "-dBATCH", "-dNOPAUSE", "-sDEVICE=bbox", pdf_path],
                capture_output=True, text=True, timeout=120,
            )
        except OSError as exc:
            last_err = exc
            continue
        m = None
        for m in re.finditer(
                r"%%HiResBoundingBox:\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)",
                proc.stderr):
            pass
        if m:
            return tuple(map(float, m.groups()))
        last_err = proc.stderr[-300:]
    sys.exit(f"Ghostscript bbox failed: {last_err}")


def crop_pdf(name, margin_pt=3.0):
    """Crop a PDF to its ink (+margin) with an xelatex viewport."""
    x0, y0, x1, y1 = gs_bbox_pt(name)
    x0, y0 = x0 - margin_pt, y0 - margin_pt
    x1, y1 = x1 + margin_pt, y1 + margin_pt
    tex_lines = [
        BS + "documentclass[border=0pt]{standalone}",
        BS + "usepackage{graphicx}",
        BS + "begin{document}%",
        BS + f"includegraphics[viewport={x0:.1f} {y0:.1f} {x1:.1f} {y1:.1f},clip]"
        + f"{{{name}}}%",
        BS + "end{document}",
    ]
    Path("crop_tmp.tex").write_text(NL.join(tex_lines), encoding="utf-8")
    run_tool(["xelatex", "-interaction=batchmode", "crop_tmp.tex"])
    replace_file("crop_tmp.pdf", name)
    for junk in ("crop_tmp.tex", "crop_tmp.aux", "crop_tmp.log"):
        Path(junk).unlink(missing_ok=True)
    w, h = page_size_cm(name)
    print(f"> Cropped {name}: {w:.2f} cm x {h:.2f} cm")
    return w, h


def pdf_to_svg(name):
    """dvisvgm reads the PDF directly (no Inkscape: its PDF import can hang)."""
    try:
        subprocess.run(
            ["dvisvgm", "--pdf", name + ".pdf", "-o", name + ".svg"],
            check=True, capture_output=True, timeout=120,
        )
        print(f"> Wrote {name}.svg")
    except (OSError, subprocess.CalledProcessError,
            subprocess.TimeoutExpired) as exc:
        print(f"WARNING: SVG export failed ({exc}); PDF is still valid.")
