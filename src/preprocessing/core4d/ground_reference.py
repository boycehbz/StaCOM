"""One estimated scene floor for both people, never per-frame/person lifting.

This is an explicit working reference under neutral SMPL-X decoding, not a
recovered physical calibration. Source geometry and relative contact distances
are unchanged. Residual disagreement is retained in the audit.
"""
import numpy as np


def estimate_ground(arrays, fps=30.):
    sole = np.asarray(arrays['gt_sole_height'], dtype=np.float64)
    feet = arrays['native_joints'][:, :, 60:66].reshape(len(sole), 2, 2, 3, 3)
    speed = np.linalg.norm(np.diff(feet, axis=0)*fps, axis=-1).max(-1)
    quiet_pair = speed < .15
    quiet = np.zeros(sole.shape, bool)
    quiet[1:] |= quiet_pair
    quiet[:-1] |= quiet_pair
    low = sole <= np.quantile(sole, .35, axis=0, keepdims=True)
    candidates = sole[quiet & low]
    fallback = len(candidates) < 12
    if fallback:
        candidates = sole[low]
    height = float(np.quantile(candidates, .10))
    residual = sole-height
    return dict(height_m=height, policy='shared_sequence_stationary_sole_q10_estimate_v1',
        physical_calibration_verified=False, fallback_to_low_soles=bool(fallback),
        candidate_count=len(candidates), stationary_observation_count=int(quiet.sum()),
        stationary_residual_p05_p50_p95_m=np.quantile(residual[quiet] if quiet.any() else residual, [.05,.5,.95]).tolist(),
        below_reference_1cm_rate=float((residual < -.01).mean()),
        person_low_quantile_gap_m=float(abs(np.quantile(sole.min(-1), .05, axis=0)[0]-np.quantile(sole.min(-1), .05, axis=0)[1])))
