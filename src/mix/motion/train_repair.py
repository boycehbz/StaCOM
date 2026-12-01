"""Isolated V49 matched short test; no V50/V51 model or guide."""
import os
import sys
from mix.motion import train_shape as base
from mix.motion.repair import VERSION

WATCH, schedule_key, validate = base.WATCH, base.schedule_key, base.validate


def setup(output, epochs, contact_checkpoint):
    model, cfg, contact = base.setup(output, epochs, contact_checkpoint)
    enabled = os.environ.get('MIX_V49_REPAIR_CONTROL') != '1'
    for name, value in dict(repair_v49_enabled=enabled,
            repair_v49_event_arc=enabled and os.environ.get('MIX_V49_EVENT_ARC')=='1',
            repair_v49_condition_clock=enabled and os.environ.get('MIX_V49_CONDITION_CLOCK','1')=='1',
            shared_plan_v50_enabled=False, support_pose_training_v51=False,
            sampling_support_pose_v51=False).items():
        setattr(model, name, value)
        setattr(cfg, name, value)
    cfg.training_stage = VERSION + ('_repair' if enabled else '_control')
    return model, cfg, contact


def update(model, amp, budget, optimizer, data, epoch, step, actor):
    logged, norm, gradients = base.update(model, amp, budget, optimizer, data, epoch, step, actor)
    if model.repair_v49_enabled:
        audit = model.last_clock_repair_v49
        logged['v49_clock_conflicting_ground_frames'] = audit['contradictory_ground_frames']
        logged['v49_clock_matched_events'] = audit['matched_events']
    return logged, norm, gradients


def training_manifest():
    value = base.training_manifest()
    enabled = os.environ.get('MIX_V49_REPAIR_CONTROL') != '1'
    value.update(version=VERSION, repair_v49_enabled=enabled,
        repair_v49_event_arc=enabled and os.environ.get('MIX_V49_EVENT_ARC')=='1',
        repair_v49_condition_clock=enabled and os.environ.get('MIX_V49_CONDITION_CLOCK','1')=='1',
        disabled_designs=['shared_plan_v50', 'support_pose_v51'],
        support_teacher='V49 predicted clock: detached same-foot overlapping GT event matches for pred rollout; agreement gates for GT branches' if enabled else value['support_teacher'],
        shape_feedback_identity='same fixed identity before provisional FK; preserve pelvis' if enabled else 'original V49',
        sampling_plan='V49 original predictions; no V50 plan freeze or synthetic root landing',
        additional_training_geometry_decodes=0, additional_rollouts=0)
    if value['repair_v49_event_arc']:
        value['additional_losses'].append('v49_swing_arc_loss')
    if value['repair_v49_condition_clock']:
        value['support_teacher']='GT/Flow branches consume recorded event conditions aligned with GT pose; Pred rollout consumes live predicted events with matched execution targets'
    return value


if __name__ == '__main__':
    from mix.motion.train import main
    main(backend=sys.modules[__name__])
