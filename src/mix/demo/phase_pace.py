import json

import math

from functools import lru_cache

import numpy as np

from scipy.optimize import brentq

from mix.demo.audit_recorded_phase_speeds import measure

from mix.demo.smooth_trajectory import DATA, HZ, Stroke, read_mesh

def ease(t):
    u = np.clip(t, 0., 1.)
    return u**3 * (10. + u*(-15. + 6.*u))

@lru_cache(maxsize=16)
def phase_reference(name):
    manifest = json.loads((DATA/'conversion_manifest.json').read_text())
    records = [r for r in manifest['records'] if (r['object'], r['split']) == (name, 'train')]
    center = read_mesh(DATA/'mesh'/f'{name}.obj').bounds.mean(0)
    means, peaks, ids = [], [], []
    for r in records:
        with np.load(DATA/'sequences'/(r['source_id']+'.npz')) as z:
            p = z['obj_pose'].astype(float)
        xyz = p[:, :3, :3] @ center + p[:, :3, 3]
        phase = measure(xyz, .1, .8)
        if phase is None:
            continue
        step = np.diff(xyz, axis=0)*HZ
        components = (step[:, 1], np.linalg.norm(step[:, [0, 2]], axis=1), -step[:, 1])
        edges = phase['frames']
        peaks.append([float(v[math.ceil(a):math.floor(b)].max())
                      for v, a, b in zip(components, edges, edges[1:])])
        means.append(phase['mps'])
        ids.append(r['source_id'])
    if not ids:
        raise ValueError(f'No measurable training carry phases for {name}')
    return np.asarray(means), np.max(peaks, axis=0), ids

def carry_progress(u):
    u = np.clip(u, 0., 1.)
    # The broad ramp gives a usable cruise speed. The cosine term keeps increasing
    # and decreasing through the middle, so there is no constant-speed shelf.
    return (.70*Stroke(1., .20, .60, 1.25).position(u) +
            .30*(u-np.sin(2*np.pi*u)/(2*np.pi)))

def carry_progress_long(u):
    u = np.clip(u, 0., 1.)
    # Most distance is covered at a moderate pace, with a short, smooth central push.
    return (.89*Stroke(1., .12, .76, 1/.88).position(u) +
            .06*(u-np.sin(2*np.pi*u)/(2*np.pi)) + .05*ease((u-.385)/.23))

def phase_strokes(ref, length, lift, window, lateral_cap, quantile, sketch=None):
    if (not ref['object'] or len(window) != 2 or not np.isfinite(window).all() or
            not 0 < window[0] <= window[1] <= 2048/HZ or not 0 < quantile < 1 or lift <= 0):
        raise ValueError('Phase pace needs a training reference, positive lift, ordered time window and quantile in (0,1)')
    means, peaks, ids = phase_reference(ref['object'])
    target = np.array([np.median(means[:, 0]), np.quantile(means[:, 1], quantile), np.median(means[:, 2])])
    crossing = [brentq(lambda x: ease(x)-q, 0., 1.) for q in (.10, .80)]
    # Convert 10%-80% mean velocities to full quintic stroke durations.
    up, down = np.maximum(.7*lift/(np.diff(crossing)[0]*target[[0, 2]]),
                          1.875*lift/peaks[[0, 2]])
    # Don't compress a short path into an impulse just to hit its phase average.
    # 1.475 is the continuous maximum-to-mean ratio of carry_progress.
    hcap = min(lateral_cap, ref['peak_horizontal_mps'], peaks[1], 1.475*target[1])
    high = math.floor(window[1]*HZ+1e-9)
    # Keep the established timing whenever it fits. Try the shorter peak only
    # when the broad peak cannot satisfy the training speed and duration limits.
    for progress in (carry_progress, carry_progress_long):
        best = None
        for candidate in _candidates(progress, length, hcap, high, up, down, lift, window, ref, peaks, means, ids, quantile, target, sketch):
            if best is None or candidate[0] < best[0]:
                best = candidate
        if best is not None:
            return best[1:]
    raise ValueError('No smooth three-phase carry fits the distance, lift, curvature and duration; '
                     'widen --pace-window or reduce --distance/--lift.')

def _candidates(progress, length, hcap, high, up, down, lift, window, ref, peaks, means, ids, quantile, target, sketch=None):
    # The alternate profile has a different peak/mean ratio; speed is checked
    # on the actual exported samples below.
    min_ratio = 1.475 if progress is carry_progress else 1.
    for ticks in range(max(5, math.floor(min_ratio*length/hcap*HZ)), high):
        carry = ticks/HZ
        for overlap in (.20, .32, .44, .56, .68, .78, .86, .92):
            start = (1-overlap)*up
            land = start + carry - overlap*down
            if land < up:
                continue
            end = land + down
            n = max(math.ceil(window[0]*HZ-1e-9), math.ceil((end+.24)*HZ)+1)
            if n > high:
                continue
            rest = ((n-1)/HZ-end)/2
            t = np.arange(n)/HZ - rest
            s = length*progress((t-start)/carry)
            if sketch is not None:
                s=sketch.retime(s)
                if sketch.lateral_acceleration(s,HZ).max()>.65:
                    continue
            h = lift*(ease(t/up)-ease((t-land)/down))
            vx, vy = np.diff(s)*HZ, np.diff(h)*HZ
            sustained = (np.lib.stride_tricks.sliding_window_view(vx, HZ).min(1).max()
                         if len(vx) >= HZ else 0.)
            if (vx.max() > hcap or vy.max() > peaks[0] or -vy.min() > peaks[2] or
                    sustained > ref['sustained_cap_mps'] or np.hypot(vx, vy).max() > ref['peak_3d_mps']):
                continue
            stats = measure(np.column_stack((s, h, np.zeros_like(s))), .1, .8)
            if stats is None or np.any(np.array(stats['mps']) > means.max(0)):
                continue
            score = np.abs(np.log(np.array(stats['mps'])/target)) @ [1., 3., 1.] + .05*abs(overlap-.44)
            yield (score, s, h, dict(object=ref['object'], split='train', source_sequences=ids,
                        horizontal_profile=progress.__name__,
                        target_quantiles=[.5, quantile, .5], target_phase_mps=target.tolist(),
                        train_phase_mean_max_mps=means.max(0).tolist(), train_step_max_mps=peaks.tolist(),
                        measured_phase=stats, hold_each_s=rest, lift_s=up, horizontal_start_s=rest+start,
                        horizontal_duration_s=carry, descent_start_s=rest+land, descent_s=down,
                        horizontal_peak_mps=float(vx.max()), sustained_1s_mps=float(sustained)))
