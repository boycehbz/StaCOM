"""MIX round2: fresh contact-feedback/support model with cached complete losses."""
import sys
import torch
from model.motion import ContactSupportModel, SETTINGS
from mix.motion import setup as constructors
from mix.motion import contact_support as v2
from mix.motion import validation
from mix.motion.support_training import EXTRA
from mix.motion.support_loss_policy import manifest as support_policy_manifest
from mix.motion.probe_contact_support import evaluation_items,metrics,summarize
from mix.motion.device import to_device
from mix.motion.checkpoint_io import inference

VERSION='mix_contact_support_v3_from_scratch'
WATCH=('hand_feedback_v2.2.weight',)


def setup(output,epochs,contact_checkpoint):
    model,cfg,contact=constructors.setup(output,epochs,contact_checkpoint,
        model_class=ContactSupportModel,config_overrides=dict(mix_v2=dict(SETTINGS),
        support_training_v3_enabled=True,sampling_support_guidance_v3=True,
        disable_legacy_predicted_support_losses=True,
        repair_v11_enabled=False,arm_contact_guard_scope='expanded_v22'))
    cfg.training_stage=VERSION
    return model,cfg,contact


def schedule_key(source,actor):
    return source if actor is None else f'{source}_actor{actor}'


def update(model,amp,budget,optimizer,data,epoch,step,actor):
    logged,norm=v2.update(model,amp,budget,optimizer,data,epoch,step,actor)
    watch=('out.linear.weight','plan_head.weight','event_book_head.events.weight',
        'joint_sparse_spatial.weight','root_state_correction.weight','root_residual_v23.weight')+WATCH
    gradients={n:float(p.grad.norm()) if p.grad is not None else 0.
        for n,p in model.named_parameters() if n in watch}
    return logged,norm,gradients


def training_manifest():
    return dict(training_guidance=False,sampling_guidance_version='predicted_phase_support_guidance_v3',
        support_loss_policy=support_policy_manifest(),
        additional_losses=['v2_contact_execution_loss','v2_support_ground_loss',
            'v2_support_stationary_loss','v2_floor_penetration_loss',*EXTRA],
        support_teacher='recorded sparse events in every training branch; derived sole baseline; immutable caches',
        support_clock='physical15Hz; no synthetic new event times',
        auxiliary_schedule='independent counters for CORE and each observed OMOMO slot',
        schedule='complete8_v35_per_dataset_and_observed_actor_counter',
        selection_policy='original full raw calibration only; guided diagnostic never chooses best',
        guided_diagnostic='2 Core calibration windows plus 1 OMOMO window in both slots, each epoch',
        contact_cache_policy='reuse completed MIX touch epoch45 and hash-matched cached predictions')


@torch.no_grad()
def validate(model,core,omomo,steps=20,omomo_limit=16):
    result=validation.validate(model,core,omomo,steps,omomo_limit)
    calibration=dict(core4d=core,omomo=omomo)
    items=evaluation_items(calibration,2,1)
    diagnostic={}
    for enabled in (False,True):
        records=[]
        for item in items:
            data=to_device(calibration[item['dataset']]['pairs'][item['index']]);source=inference(data)
            # Object-only geometry is permitted at inference; never pass GT
            # motion/event fields just to enable the guide's collision guard.
            source.update({k:v for k,v in data.items() if k.startswith(('collision_','training_body_collision_'))})
            source.update({k:data[k] for k in ('foot_object_cloud_v54','object_bottom_v54','object_mesh_path') if k in data})
            with model.observed_actor(item['actor']):
                motion=model.sample(source,steps=steps,seed=2000+item['index'],guidance=enabled)
                rows=metrics(model,motion,source,data,item['actor'])
            records.append(dict(item,actors=rows))
        diagnostic['guided' if enabled else 'raw']=dict(records=records,summary=summarize(records))
    result['support_diagnostic']=diagnostic
    return result


if __name__=='__main__':
    from mix.motion.train import main
    main(backend=sys.modules[__name__])
