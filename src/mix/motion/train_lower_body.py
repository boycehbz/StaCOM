"""Fresh cached MIX round7: teach root placement full lower-body clearance."""
import os
import sys
from mix.motion import train_feasible_fresh as base
from mix.motion.lower_body_collision import VERSION, REGIONS, ROOT_LOSS

WATCH, schedule_key, update, validate = base.WATCH, base.schedule_key, base.update, base.validate


def setup(output, epochs, contact_checkpoint):
    model, cfg, contact = base.setup(output, epochs, contact_checkpoint)
    model.lower_body_collision_v52 = cfg.lower_body_collision_v52 = True
    cfg.training_stage = VERSION
    if os.environ.get('MIX_V52_SHORT_TEST') == '1':
        cfg.lr = 1e-5
    return model, cfg, contact


def training_manifest():
    value = base.training_manifest()
    short = os.environ.get('MIX_V52_SHORT_TEST') == '1'
    value.update(version=VERSION, lower_body_collision_v52=True,
        body_scope=list(REGIONS), direct_root_collision='detached generated body offsets at predicted horizontal root',
        sampling_guidance_version=VERSION, body_surface_points_per_region=64,
        additional_training_geometry_decodes=0, additional_rollouts=0,
        preserved='contact, support, reach, gait, posture, AMP, OMOMO task transfer, pair collision',
        accepted_short_test=None, base_learning_rate=1e-5 if short else 1e-4,
        fresh_training_run=not short,
        additional_root_loss_weight=2., body_clearance_weight=4.,guide_body_clearance_weight=12.,
        regional_guard_peak_floor_m=.010,regional_guard_mean_floor_m=.003)
    if short:
        value.update(from_scratch=False, optimizer_initialization='restored for matched short continuation; lr1e-5')
    value['additional_losses'] = list(value['additional_losses'])+[ROOT_LOSS]
    return value


if __name__ == '__main__':
    from mix.motion.train import main
    main(backend=sys.modules[__name__])
