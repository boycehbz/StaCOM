from pathlib import Path

import torch

from utils.io import ROOT,sha256,write_json,now

from mix.motion.pair_setup import setup as base_setup,CONFIG,CONTACT_SHA

from preprocessing.core4d.ground_windows import build

from mix.motion.objectives.posture_constraints import WEIGHTS,VERSION,rollout,actor_metrics

def setup(output,epochs,natural_arms=False,contact_priority_v19=False,raw_constraints_v22=False):
    if contact_priority_v19 and not natural_arms:
        raise ValueError('V19 training requires natural-arm supervision')
    model,cfg,contact=base_setup(output,epochs)
    cfg.experiment_name='double_round2';cfg.training_stage='double_round2_posture_amp_from_scratch'
    cfg.seed=42;cfg.posture_v12_enabled=True;cfg.posture_v12_weights=dict(WEIGHTS)
    cfg.amp_revised_enabled=True;cfg.amp_revised_weight=2.;cfg.gait_amp_epoch_origin=0
    cfg.amp_v12_scope='body_joints_1_to_21; root_shape_fingers_detached; planner_gradient_protected'
    cfg.amp_revised_statistics_root=str(ROOT/'double_motion_model_result/cache_posture_amp_v12')
    model.posture_v12_enabled=True;model.posture_v12_weights=dict(WEIGHTS)
    # V8 supersedes the old V7 side head; freeze the unused residual explicitly.
    model.event_book_head.side_residual.requires_grad_(False)
    if natural_arms:
        from mix.motion.pair.natural_arm import build,install,TRAIN_WEIGHTS
        from mix.motion.pair_config import DATA
        prior=build(DATA)
        cfg.experiment_name=Path(output).name
        cfg.training_stage='double_natural_arm_v18_posture_amp_from_scratch'
        cfg.natural_arm_v18_enabled=True
        cfg.arm_contact_gradient_protection=True
        # The legacy-checkpoint Board probe fails contact with a strict
        # envelope. Train the prior first; do not enable that candidate solve.
        cfg.natural_arm_v18_refine=False
        cfg.natural_arm_prior_path=str(prior)
        cfg.natural_arm_prior_sha256=sha256(prior)
        cfg.natural_arm_v18_weights=dict(TRAIN_WEIGHTS)
        install(model,cfg)
        model.natural_arm_v18_refine=False
        model.arm_contact_gradient_protection=True
    if contact_priority_v19:
        cfg.training_stage='double_v19_contact_priority_posture_amp_from_scratch'
        cfg.contact_priority_v19_enabled=True
        cfg.contact_priority_v19_iterations=80
        model.contact_priority_v19_enabled=True
        model.contact_priority_v19_iterations=80
    if raw_constraints_v22:
        from mix.motion.pair.training import enable
        enable(model,cfg)
        cfg.experiment_name=Path(output).name
    return model,cfg,contact

def branch(model,amp,budget,data,epoch,roll=False,preflight=False):
    if getattr(model,'raw_constraints_v22_enabled',False):
        from mix.motion.pair.training import aligned_training_data
        data=aligned_training_data(data)
    if roll and getattr(model,'raw_constraints_v22_enabled',False):
        from mix.motion.objectives.raw_constraints import rollout as raw_rollout
        from mix.motion.pair.training_compute import budget as rollout_budget
        losses,motion=raw_rollout(model,data,*rollout_budget(model))
    elif roll:losses,motion=rollout(model,data,8)
    else:losses=model(data);motion=model.last_training_motion
    expected={'posture_'+k+'_loss' for k in WEIGHTS}
    if getattr(model,'raw_constraints_v22_enabled',False):
        from mix.motion.objectives.raw_constraints import WEIGHTS as RAW_WEIGHTS
        expected|={'raw22_'+k+'_loss' for k in RAW_WEIGHTS if k!='contact'}
        expected.add('v10_contact_loss')
    if getattr(model,'natural_arm_v18_enabled',False):
        expected|={'posture_'+k+'_loss' for k in model.natural_arm_v18_weights}
    if not expected<=losses.keys():raise RuntimeError('Posture training chain incomplete')
    if getattr(model,'body_standing_v24_enabled',False):
        from mix.motion.pair.body_standing import losses as body24_losses
        losses.update(body24_losses(model,motion,data))
    arm_metrics={}
    if getattr(model,'raw_constraints_v22_enabled',False) or (getattr(model,'natural_arm_v18_enabled',False) and getattr(model,'arm_contact_gradient_protection',True)):
        from mix.motion.pair.arm_contact_training import protected_base
        guard_data=data
        if getattr(model,'raw_constraints_v22_enabled',False):
            from mix.motion.objectives.raw_constraints import contact_targets
            guard_data=contact_targets(data)
        base,arm_metrics=protected_base(losses,motion,guard_data,getattr(model,'arm_contact_guard_scope','expanded_v22'))
    else:base=sum(losses.values())
    base=base*(.5 if roll else 1.)
    real,fake,ids=amp.prepare(model,motion,data)
    dm=amp.discriminator_step(real,fake)
    adversarial=amp.generator_loss(fake,epoch)*(.5 if roll else 1.)
    if not torch.isfinite(base+adversarial):raise RuntimeError('Nonfinite posture/AMP loss')
    probe={}
    if preflight and ids:
        grad=torch.autograd.grad(adversarial,motion,retain_graph=True)[0]
        for name,indices in dict(spine=[3,6,9],head=[12,15],arms=[13,14,16,17,18,19,20,21],legs=[1,2,4,5,7,8,10,11]).items():
            probe[name]=float(grad[...,:312].reshape(*grad.shape[:2],52,6)[:,:,indices].norm())
        probe['root_shape_finger_max']=float(torch.cat((grad[...,:6],grad[...,132:]),-1).abs().max())
        if probe['root_shape_finger_max']!=0 or not all(probe[k]>0 for k in ('spine','head','arms','legs')):
            raise RuntimeError('AMP does not reach intended body scope: '+str(probe))
    gm=budget.backward(model,base,adversarial)
    logged={k:float(v.detach()) for k,v in losses.items()}
    logged.update(arm_metrics)
    logged.update({'amp_'+k:v for k,v in dm.items()})
    logged.update(amp_loss=float(adversarial.detach()),amp_clips=len(ids),amp_clip_frames=amp.length,
        amp_skipped_short_window=float(not ids),**gm)
    if '_raw22_compatible_pred_hands' in data:
        logged['raw22_compatible_pred_hand_fraction']=float(data['_raw22_compatible_pred_hands'].float().mean())
    model.last_training_motion=None
    return logged,probe
