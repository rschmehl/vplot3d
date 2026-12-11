"""Example figure for nudge_labels.py: reference frames of a tethered kite.

The wind frame (x_w, y_w, z_w) at the ground station O, the tether sphere,
the attachment point B at azimuth phi and elevation beta, the spherical
frame (e_phi, e_beta) at B with the tangential velocity v_tau, and the
course frame (e_chi, e_n, e_r) drawn at O.

It follows the layout nudge_labels.py expects of any figure script:

  * the scene is built at IMPORT time and left in the module globals
    ``fig`` and ``ax`` -- nudge_labels imports the module to get them;
  * every label is ``ax.annotate3D(text, xyz=..., xytext=(dx, dy))`` with a
    literal ``(dx, dy)`` tuple, which is what ``s`` in nudge_labels rewrites;
  * ``MACROS``, ``FONTSIZE_TEX``, ``BASELINESKIP_TEX`` and ``TARGET_CM`` are
    module constants (nudge_labels reads them to size the label boxes);
  * the audit and the save run only under ``if __name__ == "__main__"``.

From the examples folder, run it directly to audit the labels and write
figures/nudge_labels_example.pdf; run
``python -m vplot3d.nudge_labels nudge_labels_example`` to place the labels
by hand.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vplot3d import init_view, Point, Line, Vector, ArcMeasure, save_svg_tex

from vplot3d.figure_audit import audit_labels
from vplot3d.panel_tools import crop_pdf, enter_figures_dir, pdf_to_svg

MACROS = Path(__file__).resolve().parents[1] / "data" / "macros.tex"

# Printed size: the crop step reports the point size the labels print at
# when the figure is included TARGET_CM wide. Aim for ~8.5 pt; a wider
# target needs a smaller FONTSIZE_TEX.
FONTSIZE_TEX = 23
BASELINESKIP_TEX = 25
TARGET_CM = 12.0

C_INK, C_GROUND = "k", "0.50"
LW_AXIS, LW_TRIAD, LW_VEC, LW_ARC, LW_DASH = 2.0, 1.5, 2.0, 1.0, 0.7
ARROW = "Arrow1Mend"
Z_SURF, Z_REF, Z_TETHER, Z_ARC, Z_TRIAD, Z_VEL, Z_LBL = 1, 8, 10, 12, 60, 62, 200
VIEW_ELEV, VIEW_AZIM = 10, 55

# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
R = 200.0                    # tether-sphere radius (drawing units)
PHI = np.deg2rad(25.0)       # azimuth of B
BETA = np.deg2rad(42.0)      # elevation of B
CHI = np.deg2rad(55.0)       # course angle, 0 towards the zenith, clockwise from outside

e_r = np.array([np.cos(BETA) * np.cos(PHI), np.cos(BETA) * np.sin(PHI), np.sin(BETA)])
e_phi = np.array([-np.sin(PHI), np.cos(PHI), 0.0])
e_beta = np.cross(e_r, e_phi)
e_chi = np.cos(CHI) * e_beta + np.sin(CHI) * e_phi
e_n = np.cross(e_r, e_chi)
pos = R * e_r                # attachment point B

TRIAD_LEN, COURSE_LEN, VTAU_LEN = 34.0, R / 3.0, 56.0

# --------------------------------------------------------------------------- #
# Canvas
# --------------------------------------------------------------------------- #
fig = plt.figure()
ax = fig.add_subplot(projection="3d", proj_type="ortho", computed_zorder=False)
ax.set_axis_off()
init_view(width=1400, height=900, xmin=-R - 20, xmax=R - 50, ymin=-R, ymax=R,
          zmin=0, zmax=R, zoom=2, elev=VIEW_ELEV, azim=VIEW_AZIM)

PO = np.zeros(3)
Point(PO, shape="Point1M", zorder=100, color=C_INK)
ax.annotate3D(r"$O$", xyz=PO, xytext=(-1.58, -1.92), zorder=Z_LBL)

# Wind frame and wind arrow
axis_len = 1.15 * R
for e_ax, lbl, nudge in (
    (np.array([1.0, 0.0, 0.0]), r"$\vxw$", (1.40, -1.20)),
    (np.array([0.0, 1.0, 0.0]), r"$\vyw$", (0.60, -0.40)),
    (np.array([0.0, 0.0, 1.0]), r"$\vzw$", (-2.64, -0.87)),
):
    Vector(PO, e_ax * axis_len, shape=ARROW, linewidth=LW_AXIS, zorder=50, color=C_INK)
    ax.annotate3D(lbl, xyz=e_ax * axis_len, xytext=nudge, zorder=Z_LBL)

vw_tail = np.array([-1.38 * R, 0.0, 0.45 * R])
vw_vec = np.array([0.40 * R, 0.0, 0.0])
Vector(vw_tail, vw_vec, shape=ARROW, linewidth=LW_VEC, zorder=50, color=C_INK)
ax.annotate3D(r"$\vvw$", xyz=vw_tail + 0.5 * vw_vec, xytext=(-1.09, 1.05), zorder=Z_LBL)

# Course frame, parallel-transported to O
for e_ax, lbl, nudge in (
    (e_chi, r"$\vechi$", (0.40, -0.40)),
    (e_n, r"$\ven$", (-0.25, 1.00)),
    (e_r, r"$\ver$", (-2.21, -0.31)),
):
    Vector(PO, e_ax * COURSE_LEN, shape=ARROW, color=C_INK, linewidth=LW_TRIAD,
           zorder=Z_TRIAD)
    ax.annotate3D(lbl, xyz=e_ax * COURSE_LEN, xytext=nudge, zorder=Z_LBL)

# Ground disk
r_g, th_g = np.meshgrid(np.linspace(0.0, R, 30), np.linspace(0.0, 2 * np.pi, 121))
ax.plot_surface(r_g * np.cos(th_g), r_g * np.sin(th_g), np.zeros_like(r_g),
                color=C_GROUND, alpha=0.10, linewidth=0, zorder=Z_SURF)

# Sphere wireframe and the phi/beta reference lines (dashed)
dash = {"color": C_INK, "linewidth": LW_DASH, "linestyle": "--", "zorder": Z_REF}
th = np.linspace(-np.pi / 2, np.pi / 2, 181)
plt.plot(R * np.cos(th), R * np.sin(th), np.zeros_like(th), **dash)
plt.plot([0, 0], [-R, R], [0, 0], **dash)
th = np.linspace(0, np.pi, 181)
plt.plot(np.zeros_like(th), R * np.cos(th), R * np.sin(th), **dash)
th = np.linspace(0, np.pi / 2, 91)
plt.plot(R * np.cos(th), np.zeros_like(th), R * np.sin(th), **dash)
plt.plot([0, R], [0, 0], [0, 0], **dash)
plt.plot([0, R * np.cos(PHI)], [0, R * np.sin(PHI)], [0, 0], **dash)
plt.plot(R * np.cos(th) * np.cos(PHI), R * np.cos(th) * np.sin(PHI), R * np.sin(th), **dash)
th = np.linspace(-np.pi / 2, np.pi / 2, 181)
plt.plot(R * np.cos(BETA) * np.cos(th), R * np.cos(BETA) * np.sin(th),
         np.full_like(th, R * np.sin(BETA)), **dash)

# Azimuth and elevation arc measures
r_ang = 0.6 * R
g_k = np.array([np.cos(PHI), np.sin(PHI), 0.0])
ArcMeasure(PO, np.array([1.0, 0.0, 0.0]), g_k, vn=np.array([0.0, 0.0, 1.0]),
           radius=r_ang, linewidth=LW_ARC, shape=ARROW, color=C_INK, zorder=Z_ARC)
xyz_phi = 1.15 * r_ang * np.array([np.cos(PHI / 2), np.sin(PHI / 2), 0.0])
ax.annotate3D(r"$\phi$", xyz=xyz_phi, xytext=(-0.46, 1.40), zorder=Z_LBL)

ArcMeasure(PO, g_k, e_r, vn=e_phi, radius=r_ang, linewidth=LW_ARC, shape=ARROW,
           color=C_INK, zorder=Z_ARC)
xyz_beta = 1.15 * r_ang * np.array([np.cos(PHI) * np.cos(BETA / 2),
                                    np.sin(PHI) * np.cos(BETA / 2), np.sin(BETA / 2)])
ax.annotate3D(r"$\beta$", xyz=xyz_beta, xytext=(0.02, 1.42), zorder=Z_LBL)

# Tether, attachment point B, spherical frame and tangential velocity at B
Line(PO, pos, zorder=Z_TETHER, color=C_INK, linewidth=1)
Point(pos, shape="Point1M", scale=1, zorder=Z_TRIAD + 5, color=C_INK)
ax.annotate3D(r"$B$", xyz=pos, xytext=(-0.34, -3.28), zorder=Z_LBL)

for e_ax, lbl, nudge in (
    (e_phi, r"$\vephi$", (-0.33, -1.67)),
    (e_beta, r"$\vebeta$", (1.01, -0.54)),
):
    Vector(pos, e_ax * TRIAD_LEN, shape=ARROW, color=C_INK, linewidth=LW_TRIAD,
           zorder=Z_TRIAD)
    ax.annotate3D(lbl, xyz=pos + e_ax * TRIAD_LEN, xytext=nudge, zorder=Z_LBL)

Vector(pos, VTAU_LEN * e_chi, shape=ARROW, zorder=Z_VEL, color=C_INK, linewidth=LW_VEC)
ax.annotate3D(r"$\vec{v}_\tau$", xyz=pos + VTAU_LEN * e_chi, xytext=(-0.02, -0.88),
              zorder=Z_LBL)

# --------------------------------------------------------------------------- #
# Audit, save, crop
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    NAME = "nudge_labels_example"
    enter_figures_dir()
    n_bad = audit_labels(ax, fig, NAME, typeset_pt=FONTSIZE_TEX, macro_file=MACROS)
    save_svg_tex(NAME, macro_file_path=MACROS, fontsize=FONTSIZE_TEX,
                 baselineskip=BASELINESKIP_TEX, png=True, png_dpi=200)
    plt.close()
    # Crop before exiting on collisions, so there is a figure to judge them on.
    w, _ = crop_pdf(f"{NAME}.pdf")
    print(f"> At width={TARGET_CM}cm the labels print at {FONTSIZE_TEX * TARGET_CM / w:.1f} pt")
    pdf_to_svg(NAME)
    if n_bad:
        sys.exit(f"{n_bad} label collision(s) -- apply the suggested xytext shifts, "
                 "or drag the labels with nudge_labels.py, and re-run.")
