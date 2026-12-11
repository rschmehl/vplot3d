#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Aug 11 11:03:50 2022

Programmatically create 3D vector diagrams for SVG output. The following
diagram objects can be used

- text,
- points,
- lines and circular arcs,
- vectors and arc measures.

Points and arrowheads (for vectors and arc measures) are generated as SVG
markers. Vectors and arc measures are shortened such that the tip is positioned
precisely on the target point.

Note: At the time of developing this library, the MarkerKnockout feature did
not make it into the SVG2 standard. This would have been the perfect native
solution for the most painful problem addressed by this library, to make arrow
heads ending precisely at the target node:
https://svgwg.org/specs/markers/#MarkerKnockout

Mathematical symbols can be included as Latex code, which is compiled in a
postprocessing step.

@author: Roland Schmehl
"""

from abc import ABC, abstractmethod
from mpl_toolkits.mplot3d import Axes3D, art3d, proj3d
from matplotlib.text import Annotation
from matplotlib.colors import is_color_like
from vplot3d.config import Config
from pathlib import Path
import sys
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib_inline
import numpy as np
import copy
import io
import os
import xml.etree.ElementTree as ET
import textwrap
import yaml
import collections.abc

# Deep update of a nested dictionary, from https://stackoverflow.com/a/3233356
def update(d, u):
    for k, v in u.items():
        if isinstance(v, collections.abc.Mapping):
            d[k] = update(d.get(k, {}), v)
        else:
            d[k] = v
    return d

lib_path = Path(__file__).parent
dat_path = Path.cwd().parent / 'data'

# Read base configuration from package
conf_path = lib_path / 'config' / 'vplot3d.yaml'
print('> Reading package configuration file ', str(conf_path))
dict_config    = yaml.safe_load(open(conf_path, 'r'))

# Read configuration file from user-defined path
env = os.getenv('CONF_PATH')
if env is not None:
    conf_path = Path(env) / 'vplot3d.yaml'
    if not Path.is_file(conf_path):
        raise FileNotFoundError(
            'user-defined configuration file ' + str(conf_path) + ' does not exist'
        )
else:
    conf_path = Path.cwd() / 'vplot3d.yaml'

if Path.is_file(conf_path):
    print('> Reading user configuration file ', str(conf_path))
    user_dict_config   = yaml.safe_load(open(conf_path, 'r'))
    
    # Deep update package standard configuration with user-defined configuration
    dict_config = update(dict_config, user_dict_config)

# Convert updated dictionary into configuration
config = Config(dict_config)

# Default values
LINEWIDTH     = config.defaults.linewidth
FONTSIZE_RAW  = config.defaults.fontsize_raw
FONTFAMILY    = config.defaults.fontfamily
FONTSIZE      = config.defaults.fontsize
BASELINESKIP  = config.defaults.baselineskip
PLOT_ZOOM     = config.defaults.plot_zoom
rasterize_dpi = config.defaults.rasterize_dpi
ORIGIN        = config.defaults.origin
EX            = config.defaults.ex
EY            = config.defaults.ey
EZ            = config.defaults.ez
EXYZ          = config.defaults.exyz
EPS           = config.defaults.eps
XYOFF         = config.defaults.xyoff
DDEGREES      = config.defaults.ddegrees
# plot_radius   = 1

# Discretization of circular objects
DEGREES      = np.arange(0, 362, DDEGREES)
COS          = np.cos(np.radians(DEGREES))
SIN          = np.sin(np.radians(DEGREES))

# Constants
_FSCALE       = 7.547

# Lists for geometrical objects -> private
lines       = []
vectors     = []
arcs        = []
arcmeasures = []
polygons    = []
points      = []
markers     = []
meshes      = []

# Extension hook: callables invoked by wipe_canvas() so external modules
# (e.g. data/kiteV3.py) can clean up their own object registries.
_cleanup_hooks = []

def register_cleanup(fn):
    '''Register a no-argument callable to be invoked by wipe_canvas().

    Use this from extension modules that maintain their own object lists
    so wipe_canvas can fully reset the scene.
    '''
    _cleanup_hooks.append(fn)

# Open file with marker definitions
print('> Reading marker definitions from file ', str(lib_path / 'config' / 'markers.svg'))
mtree = ET.parse(lib_path / 'config' / 'markers.svg')
mroot = mtree.getroot()

# Raw Latex math - see https://github.com/matplotlib/matplotlib/issues/4938#issuecomment-783252908
RAW_MATH  = True
def _m(s):
    '''Helper method escaping backslash for raw math output
    '''
    return s.replace("$", r"\$") if RAW_MATH else s

def set_defaults(linewidth=LINEWIDTH):
    ''' Set global default values
    '''
    global LINEWIDTH
    LINEWIDTH = linewidth

def init_view(width, height,
              xmin,  xmax, ymin,  ymax, zmin,  zmax,
              zoom=1, elev=30, azim=-60):
    '''Boilerplate code to initialize the 3D vector diagram and set all
    required properties. This is a convenience function to bundle the entire
    setup of the diagram. The code below can also directly included in the
    diagram program code, for example, to modify some additional properties.

    Input
      width:  width of 2D drawing cancas in pixels
      height: height of 2D drawing cancas in pixels
      xmin:   minimum expected x-value of all 3D data in digram
      xmax:   maximum expected x-value of all 3D data in digram
      ymin:   minimum expected y-value of all 3D data in digram
      ymax:   maximum expected y-value of all 3D data in digram
      zmin:   minimum expected z-value of all 3D data in digram
      zmax:   maximum expected z-value of all 3D data in digram
      zoom:   viewing distance to model
      elev:   elevation angle of perspective
      azim:   azimuth angle of perspective
    '''

    matplotlib_inline.backend_inline.set_matplotlib_formats('svg')
    mpl.rcParams['svg.fonttype']   = 'none'
    mpl.rcParams['figure.figsize'] = figsize(width, height)

    # Without the following statement, figure size is not set correctly
    plt.gcf().set_size_inches(figsize(width, height), forward=True)
    
    # Set anticipated diagram range in data space
    ax = plt.gca()

    ax.set_xlim3d([xmin, xmax])
    ax.set_ylim3d([ymin, ymax])
    ax.set_zlim3d([zmin, zmax])

    global PLOT_ZOOM, PLOT_RADIUS
    PLOT_ZOOM = zoom
    PLOT_RADIUS = set_axes_equal(ax)

    # Diagram perspective
    ax.view_init(elev, azim)
    proj3d.persp_transformation = orthogonal_proj
    
    # update lengths if init_view() was called after creation of vector objects
    if vectors: 
        for v in vectors:
            v.adjust_length(PLOT_RADIUS, ax.elev, ax.azim)

    # update lengths if init_view() was called after creation of arcmeasure objects
    if arcmeasures:
        for a in arcmeasures:
            a.adjust_length(PLOT_RADIUS, ax.elev, ax.azim)
    
def figsize(figure_width_px, figure_height_px):
    ''' Sets figure size in inches, given a desired width and height in pixels.
    This approach is necessary because the SVG backend (print_svg) uses a
    hardcoded DPI value of 72.
    See also function save_svg, where the hardcoded points "pt" units are
    removed from the SVG root attributes width and height.

    Input
      figure_width_px:  figure width in pixels
      figure_height_px: figure height in pixels
    Output
      figsize:          figure width and height in inches
    '''
    fixed_dpi = 72    # SVG backend (print_svg) uses this hardcoded DPI value
    return figure_width_px/fixed_dpi, figure_height_px/fixed_dpi

def orthogonal_proj(zfront, zback):
    a = (zfront+zback)/(zfront-zback)
    b = -2*(zfront*zback)/(zfront-zback)
    # -0.0001 added for numerical stability as suggested in:
    # http://stackoverflow.com/questions/23840756
    return np.array([[1,0,0,0],
                     [0,1,0,0],
                     [0,0,a,b],
                     [0,0,-0.0001,zback]])

def set_axes_equal(ax):
    '''Make axes of 3D plot have equal scale so that spheres appear as spheres,
    cubes as cubes, etc..  This is one possible solution to Matplotlib's
    ax.set_aspect('equal') and ax.axis('equal') not working for 3D.

    https://stackoverflow.com/a/31364297

    Input
      ax: a matplotlib axis, e.g., as output from plt.gca().
    Output
      PLOT_RADIUS: radius of data in data space
    '''
    # get current Axes instance
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()
    # determine data rannge and offset origin
    x_range = abs(x_limits[1] - x_limits[0])
    x_middle = np.mean(x_limits)
    y_range = abs(y_limits[1] - y_limits[0])
    y_middle = np.mean(y_limits)
    z_range = abs(z_limits[1] - z_limits[0])
    z_middle = np.mean(z_limits)
    #
    # The plot bounding box is a sphere in the sense of the infinity
    # norm, hence I call half the max range the plot radius.
    PLOT_RADIUS = 0.5*max([x_range, y_range, z_range])
    #
    ax.set_xlim3d([x_middle - PLOT_RADIUS, x_middle + PLOT_RADIUS])
    ax.set_ylim3d([y_middle - PLOT_RADIUS, y_middle + PLOT_RADIUS])
    ax.set_zlim3d([z_middle - PLOT_RADIUS, z_middle + PLOT_RADIUS])

    return PLOT_RADIUS

def projected_length(beta_deg, phi_deg, vec):
    '''Project a vector from 3D data space into the viewing plane and
    return its length. Implemented is here the transformation from
    Cartesian coordinates (3D data space) into spherical coordinates,
    that can be regarded as the observers reference frame after
    reassigning the spherical vectorbase:
     e_r     -> e_x,observer (orthogonal to projection plane/display)
     e_phi   -> e_y,observer (horizontal display axis)
    -e_theta -> e_z,observer (vertical display axis)
    See https://en.wikipedia.org/wiki/Spherical_coordinate_system

    Input
      beta_deg: elevation angle in degrees
      phi_deg : azimuth angle in degrees
      vec     : 3D vector
    Output
      projected_length: projected length
    '''
    beta =np.deg2rad(beta_deg)
    phi  =np.deg2rad(phi_deg)
    lx = np.cos(beta)*np.cos(phi)*vec[0]+np.cos(beta)*np.sin(phi)*vec[1]+np.sin(beta)*vec[2]
    ly =             -np.sin(phi)*vec[0]             +np.cos(phi)*vec[1]
    lz =-np.sin(beta)*np.cos(phi)*vec[0]-np.sin(beta)*np.sin(phi)*vec[1]+np.cos(beta)*vec[2]
    return np.sqrt(ly*ly + lz*lz)

def _annotate3D(ax, text, xyz, *args, **kwargs):
    '''Add annotation `text` to an `Axes3d` instance.'''
    annotation = Annotation3D(text, xyz, *args, **kwargs)
#    ax.add_artist(annotation)

setattr(Axes3D, 'annotate3D', _annotate3D)

class Annotation3D(Annotation):
    '''Annotate the point xyz with text s

    Inspired by https://stackoverflow.com/a/42915422
    '''
    def __init__(self, s, xyz, xytext=None, fontsize=None, *args, **kwargs):
        # get current Axes instance
        self.ax = plt.gca()
        if xytext is None:
            xytext = XYOFF
        if fontsize is None:
            fontsize = FONTSIZE_RAW
        super().__init__(_m(s), xy=(0,0), xytext=xytext, fontsize=fontsize, textcoords='offset fontsize', annotation_clip=False, *args, **kwargs)
        self._verts3d = xyz
        self.ax.add_artist(self)

    def draw(self, renderer):
        xs3d, ys3d, zs3d = self._verts3d
        xs, ys, zs = proj3d.proj_transform(xs3d, ys3d, zs3d, self.axes.M)
        self.xy = (xs,ys)
        super().draw(renderer)

def _annotate2D(ax, text, xy, *args, **kwargs):
    '''Add 2D annotation `text` to an `Axes` instance.'''
    return Annotation2D(text, xy, *args, **kwargs)

setattr(Axes3D, 'annotate2D', _annotate2D)

class Annotation2D(Annotation):
    '''Annotate the 2D point xy with text s.

    Coordinates xy are interpreted according to xycoords, which defaults to 'axes fraction'.
    '''
    def __init__(self, s, xy, xytext=None, fontsize=None, xycoords='axes fraction', *args, **kwargs):
        # get current Axes instance
        self.ax = plt.gca()
        if xytext is None:
            xytext = XYOFF
        if fontsize is None:
            fontsize = FONTSIZE_RAW
        kwargs.setdefault('textcoords', 'offset fontsize')
        kwargs.setdefault('annotation_clip', False)
        super().__init__(_m(s), xy=xy, xytext=xytext, fontsize=fontsize, xycoords=xycoords, *args, **kwargs)
        self.ax.add_artist(self)

class Object3D(ABC):
    '''Abstract class for 3D objects.
    The three colors edgecolor, facecolor, bgcolor can be used to control the coloring of a specific Object3D.
    The specific meaning may vary per child class.
    '''
    @abstractmethod
    def __init__(self, p=ORIGIN, linewidth=LINEWIDTH, scale=1, zorder=0, edgecolor=None, facecolor=None, bgcolor=None, alpha=1):
        '''Constructor.

        The three colors edgecolor, facecolor and bgcolor can be used to set different color regions in the Object3D,
        depending on the specific implementation. This set could be extended in the future for more complex Object3D
        implementations.

        Input
          p         : reference point coordinates
          linewidth : line width
          scale     : scale of object, relative to p
          zorder    : parameter used for depth sorting
          edgecolor : stroke color of object
          facecolor : fill color (foreground) of object
          bgcolor   : fill color (background) of object
          alpha     : transparency of object
        '''
        # get current Axes instance
        self.ax = plt.gca()
        # reference point coordinates
        self.p = p
        # linewidth
        self.linewidth=linewidth
        # scaling factor wrt reference point p
        self.scale = scale
        # depth order
        self.zorder = zorder
        # object colors
        self.edgecolor = edgecolor
        self.facecolor = facecolor
        self.bgcolor = bgcolor
        # object transparency
        self.alpha = alpha
        # object group id
        self.gid = None

    def add_marker(self, shape, edgecolor, facecolor, bgcolor):
        '''Add a marker to the object.
        Input
          shape     : type of marker to be added
          edgecolor : stroke color of object
          facecolor : fill color (foreground) of abject
          bgcolor   : fill color (background) of abject
        '''
        # marker geometry
        self.shape = shape
        # marker style (= shape + colors)
        mec = mfc = mbc = ''
        if is_color_like(bgcolor):
            mbc = ':' + bgcolor
            mfc = ':N'
            mec = ':N'
        if is_color_like(facecolor):
            mfc = ':' + facecolor
            mec = ':N'
        if is_color_like(edgecolor):
            mec = '-' + edgecolor
        self.style = shape + mec + mfc + mbc
        # add it to the list of markers if it is not yet included
        if self.style not in [m.id for m in markers]:
            # For arrowheads we use the same stroke and fill color (i.e. edge and face color)
            markers.append(Marker(shape, self.style, edgecolor=edgecolor, facecolor=facecolor, bgcolor=bgcolor))

class Point(Object3D):
    '''Class for point objects.
    Display SVG marker objects from file markers.svg at a specific location.
    Markers scale with linewidth of the line they are attached to. We use this linewidth for scaling the Point obkects.
    Default values of colors are taken from SVG file.
    '''
    def __init__(self, p=ORIGIN, scale=1, shape='Point1M', zorder=0, color=None, edgecolor=None, facecolor=None, bgcolor=None, alpha=1, *args, **kwargs):
        '''Constructor.
        Input
          p         : point coordinates
          scale     : scaling factor
          shape     : type of marker to be added
          zorder    : parameter used for depth sorting
          color     : color of point object
          edgecolor : stroke color of point
          facecolor : fill color (foreground) of point
          bgcolor   : fill color (background) of point
          alpha     : transparency of point
        '''
        if color is not None:
            if edgecolor is None: edgecolor = color
            if facecolor is None: facecolor = color
            if bgcolor is None: bgcolor = 'w'

        super().__init__(p, scale*LINEWIDTH, 1, zorder, edgecolor, facecolor, bgcolor, alpha)
        super().add_marker(shape, edgecolor, facecolor, bgcolor)

        # set unique gid
        index = '1' if not points else str(int(points[-1].gid[len('point_'):])+1)
        self.gid = 'point_' + str(index)
        # plot a point where the marker is placed later
        line, = self.ax.plot([p[0], p[0]], [p[1], p[1]], [p[2], p[2]], zorder=self.zorder, linewidth=self.linewidth, solid_capstyle='butt', color=self.edgecolor, alpha=self.alpha, *args, **kwargs)
        line.set_gid(self.gid)
        self.line = line
        # add new point to the list of points
        points.append(self)

    def remove(self):
        self.line.remove()
        points.remove(self)

class Line(Object3D):
    '''Class for line objects.
    '''
    def __init__(self, p=ORIGIN, v=EXYZ, linewidth=LINEWIDTH, scale=1, zorder=0, color='k', alpha=1, *args, **kwargs):
        '''Constructor.
        Input
          p         : line starting point coordinates (absolute)
          v         : line end point coordinates, relative to p
          linewidth : line width
          scale     : scale of line, relative to p
          zorder    : parameter used for depth sorting
          color     : color of line
          alpha     : transparency of line
        '''
        super().__init__(p, linewidth, scale, zorder, color, None, None, alpha)

        # set unique gid
        index = '1' if not lines else str(int(lines[-1].gid[len('line_'):])+1)
        self.gid = 'line_' + str(index)
        # line segment coordinates
        self.v = v*scale
        # calculate line end point
        q = p + v

        # plot the line
        line, = self.ax.plot([p[0], q[0]], [p[1], q[1]], [p[2], q[2]], zorder=self.zorder, linewidth=self.linewidth, solid_capstyle='butt', color=self.edgecolor, alpha=self.alpha, *args, **kwargs)
        line.set_gid(self.gid)
        self.line = line
        # add new line to the list of lines
        lines.append(self)

    def remove(self):
        self.line.remove()
        lines.remove(self)

class Vector(Line):
    '''Class for vector objects, consisting of a line and an arrowhead attached to its end point.
    The arrowhead is not drawn explicitly, but added as an SVG marker object.
    '''
    def __init__(self, p=ORIGIN, v=EXYZ, linewidth=LINEWIDTH, shape='Arrow1Mend', scale=1, zorder=0, color='k', alpha=1, *args, **kwargs):
        '''Constructor.
        Input
          p         : vector origin coordinates (absolute)
          v         : vector target coordinates, relative to p
          linewidth : line width
          shape     : type of marker to be added
          scale     : scale of line, relative to p
          zorder    : parameter used for depth sorting
          color     : color of line
          alpha     : transparency of line
        '''
        super().__init__(p, v, linewidth, scale, zorder, color, alpha, *args, **kwargs)
        super().add_marker(shape, color, color, None)

        # Set unique gid
        index = '1' if not vectors else str(int(vectors[-1].gid[len('vector_'):])+1)
        self.gid = 'vector_' + str(index)
        self.line.set_gid(self.gid)
        # Remove line from the list of lines
        lines.pop()
        # Shorten vector to fit arrowhead
        ax = plt.gca()
        self.adjust_length(PLOT_RADIUS, ax.elev, ax.azim)
        # Add new vector to the list of vectors
        vectors.append(self)

    def remove(self):
        self.line.remove()
        vectors.remove(self)

    def adjust_length(self, plot_radius, elev, azim):
        '''Shorten the line to which the arrowhead is attached such that the tip of the arrowhead
        coincides with the intended vector end point. Arrowhead markers are defined in such a way
        that the base of the arrowhead (the local origin of the marker path) coincides with the end
        point of the line segment to which it is attached. Because of this, the line has to be
        shortened by the length of the arrowhead to make the tip of the arrowhead coincide with the
        actual vector end point.

        Because the shortening of the line meeds to accommodate the 2D arrowhead in display
        coordinate space, we need to apply a scaling to the shortening in 3D model coordinate space.
        In fact, the shortening in 3D model coordinate space is always larger, depending on the
        respective projection.
        '''
        v = self.v
        p = self.p
        # unit vector along original vector
        e = v/np.sqrt(v.dot(v))
        # offset for the used marker
        delta = Marker.delta(self.shape)*self.linewidth
        # correction with the minimum of figure width and height
        delta = delta/(min(mpl.rcParams['figure.figsize'])/_FSCALE)/PLOT_ZOOM
        # length of unit vector projected into display
        l = projected_length(elev, azim, e)
        # corrected endpoint
        q = p + v - e*2*plot_radius*delta/l
        # reset vector endpoint
        self.line.set_data_3d([p[0], q[0]], [p[1], q[1]], [p[2], q[2]])

class Arc(Object3D):
    '''Class for circular arc objects, discretized by concatenated equidistant line segments.
    '''
    def __init__(self, p=ORIGIN, v1=EX, v2=EY, vn=None, radius=1, linewidth=LINEWIDTH, scale=1, zorder=0, color='k', alpha=1, *args, **kwargs):
        '''Constructor.
        Input
          p         : line starting point coordinates (absolute)
          v1        : arc starting vector, relative to p
          v2        : arc target vector, relative to p (complete circle for v2=v1)
          vn        : arc normal vector (must be used when v1 and v2 are aligned!)
          radius    : radius of arc
          linewidth : line width
          scale     : scale of line, relative to p
          zorder    : parameter used for depth sorting
          color     : color of line
          alpha     : transparency of line

        The computed unit vectors e1, e2 and e3 span a local vector base in which the
        discretized arc is computed.
        '''
        super().__init__(p, linewidth, 1, zorder, color, None, None, alpha)

        # set unique gid
        index = '1' if not arcs else str(int(arcs[-1].gid[len('arc_'):])+1)
        self.gid = 'arc_' + str(index)
        # normalized starting vector spanning the arc
        self.e1 = e1 = v1 = v1/np.sqrt(np.dot(v1,v1))
        # normalized end vector spanning the arc
        self.v2 = v2 =      v2/np.sqrt(np.dot(v2,v2))
        # angle between the two vectors
        self.angle = angle = np.degrees(np.arccos(np.dot(e1,v2)))
        if angle < EPS: angle = 360
        # scaled radius
        self.radius = radius = radius*scale

        self.arc_length = angle/180*np.pi*radius
        # normal vector
        n    = np.cross(e1,v2)
        nabs = np.sqrt(np.dot(n,n))
        # normalized normal vector
        if nabs > EPS:
            e3 = n/nabs
        else:
            if vn is None:
                raise ValueError('Arc: normal vector `vn` is required when v1 and v2 are colinear')
            e3 = vn/np.sqrt(np.dot(vn,vn))
        # e1, e2 and e3 form a vectorbase
        e2 = np.cross(e3,e1)
        # find end index
        ip = np.argmax(DEGREES>angle) - 1
        # nodal points of the discretized arc
        r = p[:,np.newaxis] + radius*(e1[:,np.newaxis]*COS[np.newaxis,:ip+1] + e2[:,np.newaxis]*SIN[np.newaxis,:ip+1])
        # recalculate last node to match exactly the target point
        r[:,ip] = p + radius*(e1*np.cos(np.radians(angle)) + e2*np.sin(np.radians(angle)))
        self.r = r

        # plot the line
        arc, = self.ax.plot(r[0,:], r[1,:], r[2,:], zorder=self.zorder, linewidth=self.linewidth, solid_capstyle='butt', color=self.edgecolor, alpha=self.alpha, *args, **kwargs)
        arc.set_gid(self.gid)
        self.arc = arc
        # add new arc to the list of arcs
        arcs.append(self)

    def remove(self):
        self.arc.remove()
        arcs.remove(self)

class ArcMeasure(Arc):
    '''Class for circular arc measure objects, discretized by a number of equidistant line
    segments and an arrowhead attached to its end point. The arrowhead is not drawn explicitly,
    but added as an SVG marker object.
    '''
    def __init__(self, p=ORIGIN, v1=EX, v2=EY, vn=EZ, radius=1, linewidth=LINEWIDTH, shape='Arrow1Mend', scale=1, zorder=0, color='k', alpha=1, *args, **kwargs):
        '''Constructor.
        Input
          p         : line starting point coordinates (absolute)
          v1        : arc starting vector, relative to p
          v2        : arc target vector, relative to p
          vn        : arc normal vector (must be used when v1 and v2 are aligned!)
          radius    : radius of arc
          linewidth : line width
          shape     : type of marker to be added
          scale     : scale of line, relative to p
          zorder    : parameter used for depth sorting
          color     : color of line
          alpha     : transparency of line

        The computed unit vectors e1, e2 and e3 span a local vector base in which the
        discretized arc is computed.
        '''
        super().__init__(p, v1, v2, vn, radius, linewidth, scale, zorder, color, alpha, *args, **kwargs)
        super().add_marker(shape, color, color, None)

        # Set unique gid
        index = '1' if not arcmeasures else str(int(arcmeasures[-1].gid[len('arcmeasure_'):])+1)
        self.gid = 'arcmeasure_' + str(index)
        self.arc.set_gid(self.gid)
        # Remove line from the list of lines
        arcs.pop()
        # Shorten arc to fit arrowhead
        ax = plt.gca()
        self.adjust_length(PLOT_RADIUS, ax.elev, ax.azim)
        # Add new arc to the list of arcs
        arcmeasures.append(self)

    def remove(self):
        self.arc.remove()
        arcmeasures.remove(self)

    def adjust_length(self, plot_radius, elev, azim):
        '''Shorten the arc to which the arrowhead is attached such that the tip of the arrowhead
        coincides with the intended end point. Arrowhead markers are defined in such a way that the
        base of the arrowhead (the local origin of the marker path) coincides with the end point of
        the arc's last line segment. If the line segment is longer than the length of the arrowhead,
        the line segment can just be shortened, similar as for the shortening of the single line
        segment defining a vector. However, if the line segment is shorter than the arrowhead (which
        in most situations will be the case) one or even more line segments of the arc need to be
        removed and replaced by a longer line segment that can accomodate the arrowhead. This
        enlarged line segment is then shortened.

        For the replacement operation, we keep the target point of the arc measure, and determine
        the last node of the discretized arc that we can keep, such the entire arrowhead will fit.
        This replacement line segment is then shortened. In this way, we get a precise placement of
        the arc measure, while maintaining a clean representation of the arrowhead.

        See the Vector.adust_length() how to deal with the fact that the arrowhead is a 2D object
        in display coordinate space, while we need to shorteh the arc in 3D model coordinate space.
        '''
        # offset for the used marker
        delta = Marker.delta(self.shape)*self.linewidth
        # correction with the minimum of figure width and height
        delta = delta/(min(mpl.rcParams['figure.figsize'])/_FSCALE)/PLOT_ZOOM
        # start at tip of arrowhead and walk back on arc
        for i, alpha in enumerate(DEGREES):
            if i == 0: continue                # i = 1, 2, 3, ...
            # chord vector (determined from discrete points)
            s = self.r[:,-1] - self.r[:,-1-i]
            # chord length
            sabs = np.sqrt(s.dot(s))
            # chord unit vector (pointing towards arc end point)
            e = s/sabs
            # length of chord unit vector projected into display coordinate space
            l = projected_length(elev, azim, e)
            # endpoint correction in 3D space
            d = 2*plot_radius*delta/l
#            print(i, alpha, sabs, d)
            if sabs > d: break

        # endpoint correction in 3D space
        self.r[:,-i] = self.r[:,-1] - e*d
        # reset discrete arc data
        if i > 1: # i = 2, 3, ...
            self.arc.set_data_3d(self.r[0,:-i+1], self.r[1,:-i+1], self.r[2,:-i+1])
        else:
            self.arc.set_data_3d(self.r[0,:], self.r[1,:], self.r[2,:])

class Polygon(Object3D):
    '''Class for polygon objects.
    '''
    def __init__(self, p=ORIGIN, v=[[EXYZ]], voff=ORIGIN, linewidth=LINEWIDTH, scale=1, zorder=0, edgecolor='k', facecolor='w', alpha=1, edgecoloralpha=None, *args, **kwargs):
        '''Constructor.
        Draws a polygon with nodal points v specified relative to a reference point p.
        Input
          p              : polygon reference point coordinates, absolute
          v              : polygon nodal point coordinates, relative to p
          voff           : offset applied to nodal points, relative to p
          linewidth      : line width
          scale          : scale of polygon, relative to p
          zorder         : parameter used for depth sorting
          edgecolor      : line color of polygon
          facecolor      : fill color of polygon
          alpha          : transparency of polygon line and fill colors
          edgecoloralpha : different transparency of polygon line color
        '''
        super().__init__(p, linewidth, scale, zorder, edgecolor, facecolor, None, alpha)

        # set unique gid
        index = '1' if not polygons else str(int(polygons[-1].gid[len('polygon_'):])+1)
        self.gid = 'polygon_' + str(index)
        # colors
        self.facecolor = facecolor
        # alpha seems to not be applied to edgecolor and we do it here explicitly
        if edgecoloralpha is None:
            self.edgecoloralpha = alpha
            self.edgecolor = mpl.colors.to_rgba(edgecolor, alpha=alpha)
        else:
            self.edgecoloralpha = edgecoloralpha
            self.edgecolor = mpl.colors.to_rgba(edgecolor, alpha=edgecoloralpha)
        # scale polygon nodal points, relative to p
        self.v = [[vn*scale for vn in v[0]]]
        # compute absolute coordinates of nodal points
        r = [[p + vn for vn in self.v[0]]]
        self.r = r

        # plot the polygon
        # for zorder to have an effect one needs to disable the inherent z-sorting 
        # algorithm by setting computed_zorder=False when creating the axes3d object 
        pg = art3d.Poly3DCollection(r, zorder=self.zorder, edgecolors=self.edgecolor, facecolors=self.facecolor, linewidths=self.linewidth, alpha=self.alpha, closed=False, *args, **kwargs)
        polygon = self.ax.add_collection3d(pg)
        polygon.set_gid(self.gid)
        self.polygon = polygon
        # add new polygon to the list of polygons
        polygons.append(self)

    def remove(self):
        self.polygon.remove()
        polygons.remove(self)

    @classmethod
    def rotated(cls, p=ORIGIN, v=None, file=None, e1=None, e2=None, e3=None, voff=ORIGIN, linewidth=LINEWIDTH, scale=1, zorder=0, edgecolor='k', facecolor='w', alpha=1, edgecoloralpha=None):
        '''Simulated constructor.
        The polygon is plotted in a vector base (e1, e2, e3), of which at least two axis-directions must be specified.
        The vectors e1, e2 and e3 do not need to be normalized.

        Input
          p         : polygon reference point coordinates, absolute
          v         : polygon nodal point coordinates in (e1, e2, e3) relative to p
          file      : name of file with polygon nodal point coordinates in (e1, e2, e3) relative to p
          e1        : x-direction new vector base
          e2        : y-direction new vector base
          e3        : z-direction new vector base
          voff      : offset applied to nodal points, relative to p
          linewidth : line width
          scale     : scale of polygon, relative to p
          zorder    : parameter used for depth sorting
          edgecolor : line color of polygon
          facecolor : fill color of polygon
          alpha     : transparency of line
        '''
        # Check if at least two base vectors are specified
        if [e1 is None, e2 is None, e3 is None].count(True) > 1:
            raise ValueError('Polygon.rotated: need 2 or 3 base vectors')

        # Exactly one source of nodal coordinates must be given
        if (v is None) == (file is None):
            raise ValueError('Polygon.rotated: pass exactly one of `v` or `file`')

        # Complete the vector base
        if e1 is None:
            e1 = np.cross(e2, e3)
        e1abs = np.sqrt(e1.dot(e1))
        e1    = e1/e1abs
        if e2 is None:
            e2 = np.cross(e3, e1)
        e2abs = np.sqrt(e2.dot(e2))
        e2    = e2/e2abs
        if e3 is None:
            e3 = np.cross(e1, e2)
        e3abs = np.sqrt(e3.dot(e3))
        e3    = e3/e3abs

        if  file is not None:

            # read data from file
            data = np.loadtxt(file, skiprows=1)
            # add a zero column if data is 2D
            if data.shape[1] < 3:
                # add column
                col = np.zeros((data.shape[0],1))
                data = np.append(data, col, axis=1)
            v = [list(data)]
        # calculate polygon nodal point coordinates, relative to p
        r = [[(vn[0]*scale+voff[0])*e1 + (vn[1]*scale+voff[1])*e2 + (vn[2]*scale+voff[2])*e3 for vn in v[0]]]
        scale = 1
        return cls(p, r, voff, linewidth, scale, zorder, edgecolor, facecolor, alpha, edgecoloralpha)

class Marker:
    '''Class for marker objects for use as
    - arrowheads of vectors,
    - arrowheads of arc measures,
    - points.

    The constructor only generates the SVG code to be used for the marker.

    Color mapping: the SVG file markers.svg should contain only the following key-color combinations:

        none is never overwritten
        stroke:#000000 (black) -> edgecolor
        fill:#000000   (black) -> facecolor
        fill:#ffffff   (white) -> bgcolor

    To precisely position an arrowhead for arc measures, the marker path needs to be adjusted such that
    the base of the arrowhead (the local origin of the marker path) coincides with the end point of the
    line segment to which it is attached. This can best be achieved by adjusting the x-value of the
    translate() function of the path's transform attribute. This is easiest done in Inkscape, by first
    drawing a horizontal line and adding the desired arrowhead, then double clicking this line to show
    its two control points. Activating the XML Editor, one needs to look for the <defs> section and the
    correct <marker>. Clicking the <path> subelement of this marker, one can manually adjust the x-value
    of the translate() function until the base of the arrowhead is precisely positioned on the end
    control point of the line. The determined value is then changed in the corresponding entry of the
    paths dictionary below.

    In a second step, the corresponding value of the deltas dictionary below needs to be adjusted. The
    numerical value indicates by how far the line (vectors) or discretized arc (arcmeasures) needs to
    be shortened to position the tip of the arrowhead precisely on the target.

    It seems that value of the scale() function of the path's transform attribute and the deltas value
    are linearly related. That means that the same scaling factor can be used for scale() and deltas
    values.

    The current SVG standard (1.1) does not allow for inheritance of the color attribute from
    the object to which the marker is attached, to the marker. The new SVG standard (2) does
    but it is not implemented in webbrowsers yet. For that reason, we generate separate
    markers for each combination of marker shape and color.
    '''

    # Dictionary of path offsets (to be determined empirically for each vector marker path)
    deltas = {
        'Arrow1Mend' : 0.0204,
        'Arrow1Lend' : 0.0408
    }

    @classmethod
    def delta(cls, shape):
        '''Look up the line-shortening offset for `shape`. Raises a clear error
        if the marker is not registered as an arrowhead.
        '''
        try:
            return cls.deltas[shape]
        except KeyError:
            raise ValueError(
                f"Marker shape '{shape}' is not an arrowhead. Register a delta in "
                f"Marker.deltas to use it for Vector or ArcMeasure. "
                f"Known arrowheads: {sorted(cls.deltas.keys())}"
            ) from None

    def __init__(self, shape=None, style=None, edgecolor=None, facecolor=None, bgcolor=None, css_style='overflow:visible', refX=0, refY=0, orient='auto'):
        '''Constructor.

        Input
          shape     : type of marker to be added
          style     : marker id composed of path + (edge)color
          edgecolor : line color of marker
          facecolor : fill color of marker
          bgcolor   : background color
          css_style : CSS style
          refX      : x-displacement of marker
          refY      : y-displacement of marker
          orient    : orientation of marker
        '''
        # shape
        self.shape = shape
        # colors
        self.facecolor = facecolor
        self.edgecolor = edgecolor
        self.bgcolor = bgcolor
        # marker id composed of path + color
        self.id = style
        # marker css style
        self.css_style = css_style
        # refX and refY
        self.refX = str(refX)
        self.refY = str(refY)
        # orientation
        self.orient = orient
        # svg code
        svg = ''
        marker = mroot.find('.//defs/marker[@id="{}"]'.format(shape))
        if marker is None:
            print('Marker ' + shape + ' not found in markers.svg')
        else:
            # Iterate through all paths of the marker
            for path in marker:
                p = copy.deepcopy(path)
                # build a dictionary from the css-style information
                # Remove appended semicolon which is valid CSS but crashes the following splitting algorithm
                if p.attrib['style'][-1] == ';': p.attrib['style'] = p.attrib['style'][:-1]
                style = {pair.split(":")[0]:pair.split(":")[1] for pair in p.attrib['style'].split(";")}
                if 'stroke' in style:
                    if edgecolor is not None and style['stroke'] != 'none':
                        style['stroke'] = mpl.colors.to_hex(edgecolor)
                if 'fill' in style:
                    if mpl.colors.to_hex(style['fill']) == '#ffffff':
                        if bgcolor is not None and style['fill'] != 'none':
                            style['fill'] = mpl.colors.to_hex(bgcolor)
                    elif mpl.colors.to_hex(style['fill']) == '#000000':
                        if facecolor is not None and style['fill'] != 'none':
                            style['fill'] = mpl.colors.to_hex(facecolor)
                    else:
                        print('Color ' + str(style['fill']) + ' in marker ' + str(marker.attrib['id']) + ' in file markers.svg is not changed')
                p.attrib['style'] = ';'.join(f'{key}:{value}' for key, value in style.items())
                svg = svg + '<' + p.tag + ' ' + ' '.join(f'{key}="{value}"' for key, value in p.attrib.items()) + '/>\n'
        marker_start = '<marker id="' + self.id + '" style="' + self.css_style + '" refX="' + self.refX + '" refY="' + self.refY + '" orient="' + self.orient + '">'
        marker_end   = '</marker>'
        self.svg = marker_start + '\n' + svg + marker_end

def save_svg(file='unnamed', transparent=False):
    '''Generate, customize and save the figure's SVG code.

    Inspired by https://matplotlib.org/stable/gallery/misc/svg_filter_line.html and other sources.

    Before saving the drawing, lines for vectors and polylines for arc measures are shortened.
    See also https://stackoverflow.com/a/50797203

    `transparent`: if ``True``, the figure and axes patches are drawn with no
                   fill so the saved SVG has a transparent background.
    '''
    # Get current Axes instance and prepare axes for plotting
    ax = plt.gca()
    ax.set_box_aspect([1,1,1], zoom=PLOT_ZOOM) # requires matplotlib 3.3.0

    # Remove margins
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)

    # Save the figure as a byte string in SVG format
    f = io.BytesIO()
    plt.savefig(f, format="svg", dpi=rasterize_dpi, transparent=transparent)

    # Read in the saved SVG and define the SVG namespace
    ns = 'http://www.w3.org/2000/svg'
    ET.register_namespace("", ns)
    tree, xmlid = ET.XMLID(f.getvalue())

    # Remove the "pt" units from the width and height attributes
    tree.attrib['width']  = tree.attrib['width'].removesuffix('pt')
    tree.attrib['height'] = tree.attrib['height'].removesuffix('pt')

    # Erase the matplotlib clipPath and all references to it from the SVG
    clipPath = tree.find('.//{'+ns+'}clipPath')
    if clipPath:
        clip_path_id = clipPath.attrib['id']
    
        for defs in tree.findall('{'+ns+'}defs'):
            for cp in defs.findall('.//{'+ns+'}clipPath'):
                defs.remove(cp)
    
        for el in tree.findall(".//*[@clip-path=\"url(#" + clip_path_id + ")\"]"):
            el.attrib.pop('clip-path')

    # create the defs section with previously generated marker elements
    defs = '<defs>' + '\n'
    for m in markers:
        defs =  defs + textwrap.indent(m.svg, 2*' ') + '\n'
    defs = defs + '</defs>'

    # insert the marker definition in the svg dom tree.
    tree.insert(0, ET.XML(defs))

    # process all vectors
    for v in vectors:
        velement  = xmlid[v.gid]
        velement.set('marker-end', 'url(#' + v.style + ')')
        style = velement.find('.//{'+ns+'}path').attrib['style'].replace('stroke-opacity', 'opacity')
        velement.find('.//{'+ns+'}path').attrib['style'] = style

    # process all arcmeasures
    for a in arcmeasures:
        aelement  = xmlid[a.gid]
        aelement.set('marker-end', 'url(#' + a.style + ')')
        style = aelement.find('.//{'+ns+'}path').attrib['style'].replace('stroke-opacity', 'opacity')
        aelement.find('.//{'+ns+'}path').attrib['style'] = style

    # process all points
    for p in points:
        pelement  = xmlid[p.gid]
        pelement.set('marker-start', 'url(#' + p.style + ')')
        style = pelement.find('.//{'+ns+'}path').attrib['style'].replace('stroke-opacity', 'opacity')
        pelement.find('.//{'+ns+'}path').attrib['style'] = style

    print(f"> Saving '{file}_tex.svg'")
    ET.ElementTree(tree).write(file+'_tex.svg', encoding="utf-8")

def is_tool(name):
    '''Check whether `name` is on PATH and marked as executable. 
    See https://stackoverflow.com/a/34177358
    '''
    from shutil import which
    return which(name) is not None

def save_svg_tex(file='unnamed', macro_file_path=None, fontsize=FONTSIZE, baselineskip=BASELINESKIP, fontfamily=FONTFAMILY, svg=False, scour=True, png=None, png_dpi=300, transparent=False):
    '''Post-process a matplotlib SVG into a LaTeX-typeset figure.

    Pipeline:
      1. ``save_svg(file)`` writes ``<file>_tex.svg`` (raw LaTeX in text labels).
      2. Inkscape splits that into a graphics-only ``<file>.pdf`` and a
         ``<file>.pdf_tex`` wrapper that places each label via LaTeX.
      3. xelatex compiles the wrapper and produces a typeset ``<file>.pdf``.
      4. (Optional, ``svg=True``) Inkscape converts that PDF back to SVG and
         scour optimizes it, producing a typeset ``<file>.svg``.
      5. (Optional, ``png=True``) Inkscape rasterizes to PNG.

    Default behavior produces just the typeset PDF, which is fast and usually
    what you want. Pass ``svg=True`` if you specifically need the round-tripped
    SVG (e.g. to embed in HTML or further edit in Inkscape); you can also
    always open the PDF in Inkscape later and save as SVG manually.

    `file` may include a directory prefix (e.g. ``'../figures/myfig'``); the
    Inkscape/xelatex/scour pipeline is executed inside that directory so the
    `\\includegraphics` reference inside the generated `.pdf_tex` resolves.
    `macro_file_path` is resolved to an absolute path before any chdir.

    `svg`:  if ``True``, also produce a typeset ``<file>.svg`` (slow on first
            Inkscape run while it builds its font cache). Default ``False``.
    `scour`: when ``svg=True``, control whether scour optimization is applied.
    `png`:  if ``True`` rasterize the typeset PDF to PNG (and display it in
            Jupyter/Spyder). Default ``False``.
    `png_dpi`: rasterization resolution in DPI when ``png=True``. Default 300.
    `transparent`: if ``True``, the matplotlib SVG is saved with no figure/axes
            fill and the LaTeX wrapper requests a transparent page background,
            so the final PDF (and round-tripped SVG/PNG) has no opaque
            background. Default ``False``.
    '''
    import subprocess
    from IPython.display import display, Image

    file_path = Path(file)
    out_dir   = file_path.parent if str(file_path.parent) not in ('', '.') else None
    base      = file_path.name

    # Resolve macro path NOW (before any chdir)
    if macro_file_path is not None:
        macro_file_path = Path(macro_file_path).resolve()

    if png is None:
        png = False

    cwd_before = Path.cwd()
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        os.chdir(out_dir)
    try:
        _save_svg_tex_impl(base, macro_file_path, fontsize, baselineskip, fontfamily, svg, scour, png, png_dpi, transparent, subprocess, display, Image)
    finally:
        # Always clean intermediate tmp.* artifacts, even on error/interrupt
        for p in Path(".").glob("tmp.*"):
            try: p.unlink()
            except OSError: pass
        if out_dir is not None:
            os.chdir(cwd_before)

def _save_svg_tex_impl(file, macro_file_path, fontsize, baselineskip, fontfamily, svg, scour, png, png_dpi, transparent, subprocess, display, Image):
    # Generate, customize and save the figure's SVG code.
    save_svg(file, transparent=transparent)

    # Export svg to pdf and pdf_tex files
    if not is_tool('inkscape'):
        raise RuntimeError('Inkscape executable not found.')
    print(f"> Inkscape: {file}_tex.svg -> {file}.pdf + .pdf_tex", flush=True)
    inkscape_cmd = ['inkscape', file+'_tex.svg', '--export-type=pdf',
                    '--export-filename='+file+'.pdf', '--export-latex',
                    '--export-area-page']
    if transparent:
        # Force a transparent page background in the exported PDF; without this
        # Inkscape bakes the SVG pagecolor in as opaque white.
        inkscape_cmd.append('--export-background-opacity=0')
    run = subprocess.run(inkscape_cmd, capture_output=True, text=True)
    if run.returncode > 0:
        raise RuntimeError('Inkscape (svg -> pdf) failed:\n' + run.stdout + run.stderr)

    # Write temporary Latex file to file system
    if macro_file_path is None:
        macros = r"""% no tex macros"""
    else:
        # Use forward slashes — TeX accepts them on Windows and avoids
        # backslash sequences being parsed as control words (\U, \R, etc.).
        macros = r"""\input{""" + Path(macro_file_path).as_posix() + r"""}"""
 
    with open("tmp.tex","w") as f:
        f.writelines(r"""\documentclass{standalone}
\usepackage{xcolor}
\usepackage{graphicx}
\usepackage{fontspec}
\usepackage{lmodern}
\setmainfont{""" + str(fontfamily) + r"""}
\usepackage{transparent}
\usepackage{amsmath}
""" +
macros + 
r"""
\begin{document}
\fontsize{""" + str(fontsize) + r"pt}{" + str(baselineskip) + r"""pt}\selectfont
\input{""" + file + r""".pdf_tex}
\end{document}""")

    # Compile generated file with xelatex. Output is captured (kept off the
    # console) — on failure we extract just the error lines from tmp.log.
    if not is_tool('xelatex'):
        raise RuntimeError('xelatex executable not found.')
    print("> xelatex: tmp.tex -> tmp.pdf", flush=True)
    run = subprocess.run(['xelatex', 'tmp.tex', '--interaction=nonstopmode'],
                         capture_output=True, text=True)
    if run.returncode > 0:
        # the actual errors are in tmp.log (xelatex's transcript)
        log_excerpt = ''
        log_path = Path('tmp.log')
        if log_path.is_file():
            lines = log_path.read_text(errors='replace').splitlines()
            errs = [i for i, ln in enumerate(lines)
                    if ln.startswith('!') or 'Error' in ln or 'Undefined' in ln]
            if errs:
                window = set()
                for i in errs[:5]:
                    window.update(range(max(0, i - 1), min(len(lines), i + 4)))
                log_excerpt = '\n'.join(lines[i] for i in sorted(window))
            else:
                log_excerpt = '\n'.join(lines[-40:])
        raise RuntimeError(
            'xelatex failed (see tmp.log for full transcript):\n' + log_excerpt
        )

    if svg:
        # Convert typeset pdf back to svg. (Older versions of this script
        # passed --pdf-poppler, but the Poppler backend in Inkscape 1.3.x
        # hangs silently on Windows; default importer works fine.)
        print("> Inkscape: tmp.pdf -> tmp.svg", flush=True)
        run = subprocess.run(['inkscape', 'tmp.pdf',
                              '--export-type=svg', '--export-filename=tmp.svg'],
                             capture_output=True, text=True)
        if run.returncode > 0:
            raise RuntimeError('Inkscape (pdf -> svg) failed:\n' + run.stdout + run.stderr)

        # Optimize the svg-file
        if scour:
            if not is_tool('scour'):
                raise RuntimeError('Scour executable not found.')
            print(f"> scour: tmp.svg -> {file}.svg", flush=True)
            run = subprocess.run(['scour', 'tmp.svg', file+'.svg', '-q',
                                  '--enable-viewboxing', '--enable-id-stripping',
                                  '--enable-comment-stripping', '--shorten-ids',
                                  '--indent=none'],
                                 capture_output=True, text=True)
            if run.returncode > 0:
                raise RuntimeError('Scour failed:\n' + run.stdout + run.stderr)
        else:
            Path('tmp.svg').rename(file+'.svg')

    # Promote the typeset PDF to <file>.pdf (overwriting the graphics-only
    # intermediate Inkscape produced earlier). Drop the .pdf_tex wrapper since
    # the typeset PDF already has the labels baked in.
    Path(file+'.pdf_tex').unlink(missing_ok=True)
    try:
        os.replace('tmp.pdf', file+'.pdf')
    except PermissionError as e:
        # Windows: the target file is locked by an open PDF viewer. Move the
        # typeset PDF to a sibling name so it survives the tmp.* cleanup in
        # save_svg_tex's finally block.
        rescued = file + '_NEW.pdf'
        try:
            os.replace('tmp.pdf', rescued)
        except OSError:
            rescued = None
        raise RuntimeError(
            f"Cannot overwrite '{file}.pdf' — it appears to be open in another "
            f"program (PDF viewer, Inkscape, etc.). Close it and re-run." +
            (f" The typeset PDF was saved as '{rescued}' in the meantime."
             if rescued else "") +
            f"\nOriginal error: {e}"
        ) from None
    # Rasterize the typeset PDF to PNG at the requested DPI. Prefer pdftoppm
    # (poppler) — usually 5-10x faster than Inkscape — but it always renders
    # an opaque page, so fall back to Inkscape when transparency is requested.
    if png:
        use_pdftoppm = is_tool('pdftoppm') and not transparent
        if use_pdftoppm:
            print(f"> pdftoppm: {file}.pdf -> {file}.png @ {png_dpi} dpi", flush=True)
            run = subprocess.run(['pdftoppm', '-r', str(png_dpi), '-png',
                                  '-singlefile', file+'.pdf', file],
                                 capture_output=True, text=True)
            if run.returncode > 0 or not Path(file+'.png').is_file():
                raise RuntimeError('pdftoppm (pdf -> png) failed:\n' + run.stdout + run.stderr)
        else:
            note = " (transparent)" if transparent else ""
            print(f"> Inkscape: {file}.pdf -> {file}.png @ {png_dpi} dpi{note}", flush=True)
            cmd = ['inkscape', file+'.pdf', '--export-type=png',
                   '--export-filename='+file+'.png',
                   '--export-dpi='+str(png_dpi)]
            if transparent:
                cmd.append('--export-background-opacity=0')
            run = subprocess.run(cmd, capture_output=True, text=True)
            if run.returncode > 0 or not Path(file+'.png').is_file():
                raise RuntimeError('Inkscape (pdf -> png) failed:\n' + run.stdout + run.stderr)
        try:
            display(Image(filename=file+'.png'))
        except Exception:
            pass

    print(f"> Wrote {file}.pdf"
          + (f" + {file}.svg" if svg else "")
          + (f" + {file}.png" if png else ""), flush=True)

def save_svg2fbf(file='unnamed.fbf.svg', path='.', width=100, height=100, atype='once', fps=30):
    ''' Concatenate SVG-frames into an animated SVG. Uses svg2fb.
    
    Input
      file:   result file fbf.svg name
      path:   input folder, where the individual frames are stored as SVG files
      width:  width of 2D drawing canvas in points
      height: height of 2D drawing canvas in points
      atype:  animation type, see https://github.com/Emasoft/svg2fbf#animation-types
      fps:    temporal resolution in frames per second
    '''
    import subprocess
    from lxml import etree
    
    # Concatenate all SVG-file in directory
    if not is_tool('svg2fbf'):
        raise RuntimeError('svg2fbf executable not found.')
    run = subprocess.run(['svg2fbf', '-i'+path, '-f', 'tmp.fbf.svg', '-a', atype, '-s', str(fps), '--no-browser'],
                         capture_output=True, text=True)
    if run.returncode > 0:
        raise RuntimeError('svg2fbf failed:\n' + run.stdout + run.stderr)
    
    tree = etree.parse('tmp.fbf.svg')
    root = tree.getroot()
    
    # Setting width and height attributes of SVG file
    root.attrib['width']  = str(width)
    root.attrib['height'] = str(height)
    
    ns = 'http://www.w3.org/2000/svg'
    elem = root.find('.//{'+ns+'}animate')
    if (atype == 'once'):
        elem.set('fill', 'freeze')
    
    print('> writing animation file '+file)
    tree.write(file, encoding="utf-8", standalone=True)
    
    Path('tmp.fbf.svg').unlink()
    print('> check animation and consider deleting the folder '+path)
    
def wipe_canvas():
    ''' Clean entire canvas, including marker definitions and any objects
    registered by extension modules via register_cleanup().
    '''
    for e in list(points):      e.remove()
    for e in list(lines):       e.remove()
    for v in list(vectors):     v.remove()
    for e in list(arcs):        e.remove()
    for e in list(arcmeasures): e.remove()
    for e in list(polygons):    e.remove()
    for e in list(meshes):      e.remove()
    # Invoke extension cleanup (e.g. KiteV3 instances registered from data/kiteV3.py)
    for fn in _cleanup_hooks:
        fn()
    # Reset marker registry so unused markers from a previous frame are not embedded
    markers.clear()

