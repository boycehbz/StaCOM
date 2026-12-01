import json

import math

import numpy as np

from scipy.interpolate import PchipInterpolator

from scipy.ndimage import gaussian_filter1d

from mix.demo.smooth_trajectory import DATA, HZ, read_mesh, timed_strokes

def recorded_strokes(ref, length, lift, window, cap, speed_3d_cap):
    name = ref['object']
    if not name or len(window) != 2 or not np.isfinite(window).all() or not 0 < window[0] <= window[1] <= 2048/HZ:
        raise ValueError('Recorded pace requires a training object and a positive ordered duration range')
    records = json.loads((DATA/'conversion_manifest.json').read_text())['records']
    records = [r for r in records if (r['split'], r['object']) == ('train', name)]
    center = read_mesh(DATA/'mesh'/(name+'.obj')).bounds.mean(0)
    # Rank by distance before seeing predictions; try the next match if lift would exceed the 3D cap.
    candidates = []
    for row in records:
        with np.load(DATA/'sequences'/(row['source_id']+'.npz')) as z:
            p = z['obj_pose'].astype(float)
            valid = z['contact_valid'].reshape(len(p), -1).any(1)
        xyz = p[:, :3, :3] @ center + p[:, :3, 3]
        speed = np.linalg.norm(np.diff(xyz[:, [0, 2]], axis=0), axis=-1)*HZ
        for m in range(2*HZ, min(len(speed), 9*HZ)+1, 2):
            contact = np.lib.stride_tricks.sliding_window_view(valid, m+1).mean(1)
            ix = np.flatnonzero(contact >= .85)
            if not len(ix):
                continue
            a = np.lib.stride_tricks.sliding_window_view(speed, m)[ix]
            phase = (np.arange(m)+.5)/m
            q = np.clip(np.minimum(phase, 1-phase)/.1, 0, 1)
            sm = gaussian_filter1d(a, 2, axis=1, mode='nearest') * (q**3*(10-15*q+6*q*q))
            frames = np.ceil(length*HZ/np.maximum(sm.mean(1), 1e-8))+1
            ok = ((frames >= max(4, math.ceil(window[0]*HZ))) &
                  (frames <= math.floor(window[1]*HZ)) & (sm.max(1) <= cap))
            score = (abs(np.log(np.maximum(a.sum(1)/HZ, 1e-8)/length)) +
                     abs(np.log(np.maximum(sm.sum(1)/HZ, 1e-8)/length)))
            for j in np.flatnonzero(ok):
                candidates.append((float(score[j]), row['source_id'], int(ix[j]), m, int(frames[j]),
                                   a[j].copy(), sm[j].copy(), float(contact[ix[j]])))
    for _, seq, i, m, n, raw, sm, frac in sorted(candidates, key=lambda c: c[:5]):
        cumulative = np.r_[0., np.cumsum(sm)]
        interp = PchipInterpolator(np.linspace(0, 1, m+1), length*cumulative/cumulative[-1])
        s = interp(np.linspace(0, 1, n))
        _, h, _ = timed_strokes(length, lift, n/HZ, 0.)
        v = np.diff(s)*HZ
        if v.max() > cap or np.hypot(v, np.diff(h)*HZ).max() > speed_3d_cap:
            continue
        meta = dict(object=name, split='train', sequence=seq, start_frame=i, end_frame_inclusive=i+m,
                    contact_frame_fraction=frac, source_distance_m=float(raw.sum()/HZ),
                    raw_mean_mps=float(raw.mean()), raw_peak_mps=float(raw.max()),
                    smooth_mean_mps=float(sm.mean()), smooth_peak_mps=float(sm.max()),
                    output_mean_mps=float(v.mean()), output_peak_mps=float(v.max()), physical_hz=HZ,
                    duration_range_s=list(window), raw_horizontal_mps=raw.tolist(),
                    smoothed_reference_horizontal_mps=sm.tolist(), output_horizontal_mps=v.tolist())
        return s, h, meta
    raise ValueError('No contact-labelled training speed profile fits this distance, duration range and speed caps; '
                     'widen --pace-window, shorten the route or choose an analogous training object.')
