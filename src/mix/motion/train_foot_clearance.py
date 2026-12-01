"""Fresh round8 MIX with V53 body/root and V54 complete-foot clearance."""
import sys
from mix.motion import train_volume as base
from mix.motion.foot_cache import prepare_cache, VERSION as CACHE_VERSION

VERSION = 'mix_round8_foot_clearance_v54_from_scratch'
WATCH, schedule_key, validate = base.WATCH, base.schedule_key, base.validate


def setup(output, epochs, contact_checkpoint):
    model, cfg, contact = base.setup(output, epochs, contact_checkpoint)
    model.foot_clearance_v54 = cfg.foot_clearance_v54 = True
    cfg.training_stage = VERSION
    return model, cfg, contact


def update(model, amp, budget, optimizer, data, epoch, step, actor):
    assert data['foot_object_cloud_v54'].shape[-2:] == (4096,3)
    assert data['object_bottom_v54'].shape == data['frame_valid'].shape
    logged, norm, gradients = base.update(model, amp, budget, optimizer, data, epoch, step, actor)
    logged['v54_foot_geometry_connected'] = 1.
    return logged, norm, gradients


def training_manifest():
    value = base.training_manifest()
    value.update(version=VERSION, from_scratch=True, fresh_training_run=True,
        motion_checkpoint_loaded=None, amp_checkpoint_loaded=None,
        foot_clearance_v54=True, object_geometry_overlay=CACHE_VERSION,
        sampling_guidance_version='v54_full_foot_future_descent_and_stance_avoidance',
        root_guidance_v49='unchanged: 32cm search,34cm final-node,38cm cumulative;24cm landing targets',
        foot_training='complete foot spheres and boxes merged into existing per-actor body and direct-root clearance losses',
        future_descent_and_stance_avoidance='sampling guidance only; existing gait events retained',
        training_ground_policy='retain recorded ground and aligned V46 human targets; no unilateral floor shift',
        chair_floor_probe_policy='resting-object floor estimate belongs to inference scene preparation; not calibrated training truth',
        accepted_short_test='output/temper/mix_v54_foot_complete_e023_7objects_20261118',
        additional_training_geometry_decodes=0, additional_rollouts=0,
        contact_cache_policy='reuse completed MIX touch E45 and hash-matched cached predictions',
        guide_final_iterations=192, postprocessing=False, cma=False)
    return value


if __name__ == '__main__':
    from mix.motion.train import main
    main(backend=sys.modules[__name__])
