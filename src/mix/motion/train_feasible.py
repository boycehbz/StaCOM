"""Matched conservative V49 continuation; no V50/V51 or new datasets."""
import os
import sys
from mix.motion import train_drift as base
from mix.motion.feasible import EXTRA,VERSION

WATCH,schedule_key,validate=base.WATCH,base.schedule_key,base.validate


def setup(output,epochs,contact_checkpoint):
    model,cfg,contact=base.setup(output,epochs,contact_checkpoint)
    enabled=os.environ.get('MIX_V49_FEASIBLE_CONTROL')!='1'
    for key,value in dict(feasible_training_v49=enabled,feasible_guidance_v49=True).items():
        setattr(model,key,value);setattr(cfg,key,value)
    # Both matched arms use this rate; a plain continuation controls for it.
    cfg.lr=1e-5
    cfg.training_stage=VERSION+('_repair' if enabled else '_control')
    return model,cfg,contact


def update(model,amp,budget,optimizer,data,epoch,step,actor):
    logged,norm,gradients=base.update(model,amp,budget,optimizer,data,epoch,step,actor)
    if model.feasible_training_v49:
        logged.update(model.last_feasible_guard_v49)
    return logged,norm,gradients


def training_manifest():
    value=base.training_manifest()
    enabled=os.environ.get('MIX_V49_FEASIBLE_CONTROL')!='1'
    value.update(version=VERSION,feasible_training_v49=enabled,feasible_guidance_v49=True,
        base_learning_rate=1e-5,reason_for_lr='matched short repair: reduce unrelated placement drift',
        body_scope='torso/thigh surfaces and torso/thigh/shin pair capsules; no extra arm/hand penalty',
        support_execution='complete predicted support runs, including phase disagreement',
        recorded_side='15cm inward allowance, training only, continuous across contact release',
        contact_root_gradient='10cm near band; remove decoded XZ gradient opposing feasibility; arms unchanged',
        additional_training_geometry_decodes=0,additional_rollouts=0)
    if enabled:
        value['additional_losses']+=list(EXTRA)
        value['replaced_losses']=['v49_support_segment_loss','v49_root_support_loss']
    return value


if __name__=='__main__':
    from mix.motion.train import main
    main(backend=sys.modules[__name__])
