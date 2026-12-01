"""Matched, opt-in E030 continuations. No change to inference."""
import os
import sys
import torch
from mix.motion import train_foot_clearance as base
from mix.motion import lower_body_collision as lower
from mix.motion.contact_support import teacher_stance

VERSION = 'v56_swing_clearance_raw_backbone_probe'
WATCH, schedule_key, validate, prepare_cache = base.WATCH, base.schedule_key, base.validate, base.prepare_cache
update = base.update


def swing_clearance(depth, stance, valid):
    # Score each leg on its own recorded swing, emphasizing short collision peaks.
    legs = torch.stack([depth[..., [1,3,5]].amax(-1),depth[..., [2,4,6]].amax(-1)],-1)
    active = (stance < .5) & valid.bool()[...,None]
    loss = torch.nn.functional.smooth_l1_loss(legs/.03,torch.zeros_like(legs),reduction='none')
    parts = []
    for actor in range(len(legs)):
        for side in range(2):
            values = loss[actor,:,side][active[actor,:,side]]
            if len(values):
                parts.append(values.topk(max(1,(len(values)+4)//5)).values.mean())
    return torch.stack(parts).mean() if parts else depth.sum()*0


def setup(output,epochs,contact_checkpoint):
    model,cfg,contact = base.setup(output,epochs,contact_checkpoint)
    cfg.lr = 1.e-5
    cfg.training_stage = VERSION
    if os.environ.get('MIX_V56_CONTROL') != '1':
        from mix.motion import feasible
        original = feasible.training_losses
        def losses(model,state,data,target):
            result = original(model,state,data,target)
            depth = feasible.body_depth(state,data)
            result['v56_swing_clearance_loss'] = 2*swing_clearance(depth,teacher_stance(data),data['frame_valid'])
            return result
        feasible.training_losses = losses
    return model,cfg,contact


def training_manifest():
    return dict(base.training_manifest(), version=VERSION,from_scratch=False,fresh_training_run=False,
                parent='round8 E030', new_loss_enabled=os.environ.get('MIX_V56_CONTROL')!='1',
                base_learning_rate=1.e-5,additional_rollouts=0)


if __name__ == '__main__':
    from mix.motion.train import main
    main(backend=sys.modules[__name__])
