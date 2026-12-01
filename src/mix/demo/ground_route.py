import math

import numpy as np

SHAPES = ('line', 'arc', 'arc-line', 'line-arc')

MIXED = ('arc-line', 'line-arc')

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(12)

TAPER = .25  # Last quarter of the curved part unwinds into the straight.

def turn_distance(curve_length):
    """Integral of the unit curvature profile along a mixed route, in metres."""
    return curve_length * (1 - TAPER/2)

def _arc_then_line(s, curve_length, k):
    core = curve_length*(1-TAPER)
    w = curve_length-core
    # Exact circular portion, then integrate the tangent over the smoothstep taper.
    u = np.minimum(s, core)
    chord = u*np.sinc(k*u/(2*np.pi))
    p = chord[:, None]*np.column_stack((np.sin(k*u/2), np.cos(k*u/2)))
    span = np.clip(s-core, 0, w)
    v = span[:, None]*(1+_NODES)/(2*w)
    a = k*(core+w*(v-v**3+.5*v**4))
    p += span[:, None]/2*np.column_stack((np.sin(a)@_WEIGHTS, np.cos(a)@_WEIGHTS))
    exit_angle = k*turn_distance(curve_length)
    return p + np.maximum(s-curve_length, 0)[:, None]*[math.sin(exit_angle), math.cos(exit_angle)]

def ground_xy(s, length, bearing, shape, k, fraction):
    """Place the chord, not the initial tangent, on the requested bearing."""
    s=np.asarray(s, dtype=float)
    bearing=math.radians(bearing)
    if shape not in MIXED:
        a=bearing-k*length/2+k*s/2
        return (s*np.sinc(k*s/(2*np.pi)))[:, None]*np.column_stack((np.sin(a), np.cos(a)))
    curve_length=fraction*length
    end=_arc_then_line(np.array([length]),curve_length,k)[0]
    if shape=='arc-line':
        p=_arc_then_line(s,curve_length,k)
    else:
        # Reverse traversal and mirror, keeping the same left/right turn sense.
        p=(end-_arc_then_line(length-s,curve_length,k))*[-1,1]
        end=end*[-1,1]
    a=bearing-np.arctan2(end[0],end[1])
    return p@np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])

def mixed_curvature_for_bow(shape, length, fraction, bow):
    from scipy.optimize import brentq
    # Relative to a northbound chord only the east coordinate contributes.
    s=np.linspace(0,length,1025)
    def offset(k):
        return np.max(abs(ground_xy(s,length,0,shape,k,fraction)[:,0]))
    limit=np.pi/turn_distance(length*fraction)
    maximum=offset(limit)
    if not 0 < bow <= maximum:
        raise ValueError(f'Planar bow for this route must be positive and at most {maximum:.4f} m')
    return brentq(lambda k: offset(k)-bow,0.,limit)
