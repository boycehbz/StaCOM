"""Fresh MIX round6 with the accepted V49 feasibility/support objectives."""
import sys

from mix.motion import train_feasible as base

VERSION = 'mix_round6_feasible_v49_from_scratch'
WATCH, schedule_key, update, validate = base.WATCH, base.schedule_key, base.update, base.validate


def setup(output, epochs, contact_checkpoint):
    model, cfg, contact = base.setup(output, epochs, contact_checkpoint)
    required = ('repair_v49_enabled', 'repair_v49_condition_clock',
                'drift_training_v49', 'drift_guidance_v49',
                'feasible_training_v49', 'feasible_guidance_v49')
    for name in required:
        if not getattr(model, name, False):
            raise ValueError('Fresh round6 requires the accepted repair flag: ' + name)
    for name in ('repair_v49_event_arc', 'shared_plan_v50_enabled',
                 'support_pose_training_v51', 'sampling_support_pose_v51'):
        if getattr(model, name, False):
            raise ValueError('Retired objective unexpectedly enabled: ' + name)
    # The 1e-5 rate in the parent is for matched checkpoint continuation only.
    # Fresh initialization uses the existing MIX 5-epoch warmup/cosine schedule.
    cfg.lr = 1e-4
    cfg.training_stage = VERSION
    return model, cfg, contact


def training_manifest():
    value = base.training_manifest()
    value.update(version=VERSION, from_scratch=True,
        motion_checkpoint_loaded=None, amp_checkpoint_loaded=None,
        optimizer_initialization='fresh AdamW; base lr1e-4; 5epoch warmup, then cosine to1e-6',
        base_learning_rate=1e-4,
        reason_for_lr='fresh model/AMP initialization; accepted loss weights and guidance unchanged',
        accepted_short_test='output/temper/mix_v49_feasible_matched128_7objects_20261116',
        user_authorized_from_scratch=True,
        sampling_guidance_version='v49_feasible_placement_support_20261116',
        root_guidance_v49='continuous correction; 2cm/node normally, up to8cm near collisions; '
                          '6cm/18cm cumulative direct budget; complete-Flow per-person acceptance',
        training_guidance=False, sampling_guidance_enabled=True,
        postprocessing=False, cma=False)
    return value


if __name__ == '__main__':
    from mix.motion.train import main
    main(backend=sys.modules[__name__])
