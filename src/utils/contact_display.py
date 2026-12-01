import numpy as np

def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8))).reshape(-1, 2)

def render_weights(valid, fade_frames):
    weights = valid.astype(np.float32)
    if not fade_frames:
        return weights
    flat = weights.reshape(len(weights), -1)
    for slot in range(flat.shape[1]):
        for a, b in runs(flat[:, slot] > 0):
            ramp = np.ones(b - a)
            # Original-sequence boundaries are unknown continuation, not releases.
            if a > 0:
                u = np.minimum(1., np.arange(1, b-a+1) / (fade_frames+1))
                ramp = np.minimum(ramp, .5 - .5*np.cos(np.pi*u))
            if b < len(flat):
                u = np.minimum(1., np.arange(b-a, 0, -1) / (fade_frames+1))
                ramp = np.minimum(ramp, .5 - .5*np.cos(np.pi*u))
            flat[a:b, slot] = ramp
    return weights
