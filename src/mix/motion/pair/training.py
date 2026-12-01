from mix.motion.objectives.raw_constraints import WEIGHTS, VERSION

import torch

def aligned_training_data(data, tolerance_m=.10):
    """Choose compatible Pred or GT for each complete actor/hand window.

Recorded pose supervision cannot also require reaching a false-positive or
different object's material point. Never switch teachers within a hand's
window; never discard an example. Original cache tensors remain unchanged.
Full Pred is still evaluated separately with no GT inference inputs.
"""
    if data.get('_raw22_conditions_aligned',False):
        return data
    valid=data['frame_valid']>.5
    gt=data['contact_valid'].reshape(*valid.shape,2)>.5
    pred=data.get('conditioning_contact_valid',data['contact_valid']).reshape_as(gt)>.5
    gp=data['contact_points'].reshape(*valid.shape,2,3)
    pp=data.get('conditioning_contact_points',data['contact_points']).reshape_as(gp)
    phase_ok=((pred==gt)|~valid[...,None]).all(1)
    point_ok=(((pp-gp).norm(dim=-1)<=tolerance_m)|~gt|~valid[...,None]).all(1)
    compatible=phase_ok&point_ok
    result=dict(data)
    for key in ('points','normals','valid'):
        a=data['contact_'+key]
        b=data.get('conditioning_contact_'+key,a)
        choose=compatible[:,None,None,:]
        if key!='valid':choose=choose[...,None]
        result['conditioning_contact_'+key]=torch.where(choose,b,a)
    result['_raw22_conditions_aligned']=True
    result['_raw22_compatible_pred_hands']=compatible.detach()
    return result

def enable(model,cfg):
    if not model.posture_v12_enabled:
        raise ValueError('V22 requires connected posture V12 and AMP training')
    cfg.raw_constraints_v22_enabled=True
    cfg.raw_constraints_v22_weights=dict(WEIGHTS)
    cfg.raw22_training_version=VERSION
    cfg.raw22_training_contact_policy='whole_hand_window_compatible_pred_else_gt; identical phases and point deviation <=10cm'
    cfg.raw22_rollout_steps=20
    cfg.raw22_gradient_steps=3
    cfg.training_stage='double_raw_constraints_v22'
    cfg.validation_sampling_steps=20
    cfg.sampling_num_steps=20
    for key in ('raw_constraints_v22_enabled','raw_constraints_v22_weights',
                'raw22_rollout_steps','raw22_gradient_steps'):
        setattr(model,key,getattr(cfg,key))
    # Preserve the old checkpoint's settings unless V22 is explicitly enabled.
    # V22's sample path directly returns raw Flow and does not call a solver.
    for key in ('sampling_use_contact_guidance','sampling_use_temporal_guidance',
                'sampling_ground_projection','repair_v11_enabled','leg_chain_v20_enabled',
                'upper_body_v21_enabled','diagnostic_contact_retention','contact_priority_v19_enabled'):
        setattr(cfg,key,False);setattr(model,key,False)
    cfg.diagnostic_temporal_smoothing_sigma_frames=0.
    model.diagnostic_temporal_smoothing_sigma_frames=0.
