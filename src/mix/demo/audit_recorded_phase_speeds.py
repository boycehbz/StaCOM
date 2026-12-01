import numpy as np

from scipy.ndimage import median_filter

HZ = 15

def boundaries(y, lo, hi):
    # Median only for locating transitions; measure on the original center track.
    y = median_filter(y, size=5, mode='nearest')
    base0, base1 = np.median(y[:8]), np.median(y[-8:])
    peak = np.quantile(y, .95)
    if min(peak-base0, peak-base1) < .15:
        return None
    top = int(np.argmax(y))

    def side(a, base):
        low = base + lo*(peak-base)
        high = base + hi*(peak-base)
        # Use the low-height excursion containing the main peak, not a previous lift.
        crossings = np.flatnonzero((a[:-1] <= low) & (a[1:] > low))
        if len(crossings) == 0:
            return None
        i = int(crossings[-1])
        j = int(np.flatnonzero((a[i:-1] < high) & (a[i+1:] >= high))[0])+i
        return i + (low-a[i])/(a[i+1]-a[i]), j + (high-a[j])/(a[j+1]-a[j])

    up, rev = side(y[:top+1], base0), side(y[top:][::-1], base1)
    if up is None or rev is None:
        return None
    t = np.array([*up, len(y)-1-rev[1], len(y)-1-rev[0]])
    return t if np.min(np.diff(t)) >= 3 else None

def measure(center, lo, hi):
    t = boundaries(center[:, 1], lo, hi)
    if t is None:
        return None
    frames = np.arange(len(center))
    y = np.interp(t, frames, center[:, 1])
    s = np.r_[0., np.linalg.norm(np.diff(center[:, [0, 2]], axis=0), axis=1).cumsum()]
    arc = np.interp(t, frames, s)
    duration = np.diff(t)/HZ
    distances = np.array([y[1]-y[0], arc[2]-arc[1], y[2]-y[3]])
    if min(distances) < 0:
        return None
    return dict(frames=t.tolist(), seconds=duration.tolist(), meters=distances.tolist(),
                mps=(distances/duration).tolist())
