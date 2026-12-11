"""vplot3d - Programmatic 3D vector diagrams for SVG output.

Public API re-exported here so callers can write:

    from vplot3d import init_view, Point, Vector, save_svg_tex

Note: the package reads its yaml configuration and SVG marker definitions
at import time. To override the package defaults via a user yaml, set the
environment variable ``CONF_PATH`` to a folder containing ``vplot3d.yaml``
*before* importing this package.
"""

from vplot3d.vplot3d import (
    # View setup
    init_view,
    set_defaults,
    # Primitives
    Point,
    Line,
    Vector,
    Arc,
    ArcMeasure,
    Polygon,
    Annotation3D,
    Annotation2D,
    Marker,
    # Output
    save_svg,
    save_svg_tex,
    save_svg2fbf,
    # Scene management
    wipe_canvas,
    register_cleanup,
)

__all__ = [
    "init_view",
    "set_defaults",
    "Point",
    "Line",
    "Vector",
    "Arc",
    "ArcMeasure",
    "Polygon",
    "Annotation3D",
    "Annotation2D",
    "Marker",
    "save_svg",
    "save_svg_tex",
    "save_svg2fbf",
    "wipe_canvas",
    "register_cleanup",
]
