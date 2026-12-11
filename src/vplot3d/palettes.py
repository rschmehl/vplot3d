"""Color palettes for use across vplot3d diagrams.

- ``OKABE_ITO``: color-blind-safe set of eight hues
  (https://jfly.uni-koeln.de/color/).
- ``AWETRIM``: blues from the AWETrim thesis palette, intended as a
  *sequential* lightness ramp rather than a categorical encoding.
- ``OKABE_AWETRIM``: Okabe-Ito with ``Sky Blue`` replaced by ``YinMn Blue``
  from AWETRIM. Verified by ``scripts/palette_check.py`` to preserve
  Okabe-Ito's worst-case CVD distance (11.0 dE under tritanopia) while
  improving grayscale distinguishability.
"""

OKABE_ITO = {
    "Black": "#000000",
    "Orange": "#E69F00",
    "Sky Blue": "#56B4E9",
    "Bluish Green": "#009E73",
    "Yellow": "#F0E442",
    "Blue": "#0072B2",
    "Vermillion": "#D55E00",
    "Reddish Purple": "#CC79A7",
}

OKABE_ITO_LIST = list(OKABE_ITO.values())

AWETRIM = {
    "Space cadet":    "#262842",
    "Delft Blue":     "#293961",
    "YinMn Blue":     "#2C497F",
    "Cool gray":      "#8897BD",
    "Lavender (web)": "#E3E4FA",
}

AWETRIM_LIST = list(AWETRIM.values())

OKABE_AWETRIM = {**OKABE_ITO, "Sky Blue": AWETRIM["YinMn Blue"]}
OKABE_AWETRIM_LIST = list(OKABE_AWETRIM.values())
