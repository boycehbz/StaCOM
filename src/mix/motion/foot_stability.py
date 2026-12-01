import math

import torch

from torch.nn import functional as F

from mix.motion.foot_gait import features, targets

from mix.motion.objectives.raw_constraints import reduce_channels, robust

EXTRA = ('v47_support_plane_loss', 'v47_support_heading_loss', 'v47_foot_turn_loss')

RETIRED = ('v47_foot_turn_loss',)

POLICY_VERSION = 'v47_without_all_frame_heading_acceleration_20261115'

SETTINGS = dict(plane_weight=.75, heading_weight=.5, turn_weight=0.,
                support_tilt_deg=12., support_heading_deg_per_frame=2.,
                turn_acceleration_allowance=.04, teacher_acceleration_cap=.08,
                transition_frames=2, support_speed_mps=.20)

def effective_settings(overrides=None):
    settings = dict(SETTINGS, **(overrides or {}))
    # A saved turn_weight=.5 must not silently restore the retired objective.
    settings['turn_weight'] = 0.
    return settings

def policy_manifest():
    return dict(version=POLICY_VERSION, disabled_losses=list(RETIRED),
                effective_turn_weight=0., legacy_checkpoint_override=True,
                retained_losses=[name for name in EXTRA if name not in RETIRED],
                sampling_guidance_changed=False)

def losses(model, motion, state, data):
    settings = effective_settings(getattr(model, 'foot_stability_v47_settings', {}))
    target = targets(data, model.motion_fps)
    pred = features(state['foot_markers'])
    truth, gate = target['feature'], target['support']
    limit = math.sin(math.radians(settings['support_tilt_deg']))
    plane = reduce_channels(robust(F.relu(pred['pitch'].abs()-limit)/.10)
                            + robust(F.relu(pred['roll'].abs()-limit)/.10), gate)
    heading_costs = []
    for lag in (1, 3):
        if data['frame_valid'].shape[1] <= lag:
            continue
        support = torch.stack([gate[:, i:gate.shape[1]-lag+i]
                               for i in range(lag+1)]).amin(0)
        movement = (pred['heading'][:, lag:]-pred['heading'][:, :-lag]).norm(dim=-1)
        # Preserve genuine teacher pivots/turns; penalize excess oscillation.
        recorded = (truth['heading'][:, lag:]-truth['heading'][:, :-lag]).norm(dim=-1)
        allowance = recorded + math.radians(settings['support_heading_deg_per_frame'])*lag
        heading_costs.append(reduce_channels(robust(F.relu(movement-allowance)/(.06*lag)), support))
    zero = motion.new_zeros(())
    heading = torch.stack(heading_costs).mean() if heading_costs else zero
    # Do not evaluate or backpropagate the retired turn objective. Multiplying
    # its old value by zero would retain a graph and could propagate NaNs.
    return dict(zip(EXTRA, (settings['plane_weight']*plane,
                           settings['heading_weight']*heading,
                           zero)))
