"""V53 training entry; opt-in geometry and horizontal root escape teaching.

This module does not start training when imported. Training was stopped by
the user; the V53 probe uses identical E020 weights with new sampling guidance.
"""
import sys
from mix.motion import train_lower_body as base
from mix.motion.volume_collision import VERSION

WATCH, schedule_key, update, validate = base.WATCH, base.schedule_key, base.update, base.validate


def setup(output, epochs, contact_checkpoint):
    model,cfg,contact=base.setup(output,epochs,contact_checkpoint)
    model.volume_collision_v53=cfg.volume_collision_v53=True
    cfg.training_stage=VERSION
    cfg.mix_v2=dict(model.mix_v2,guidance_final_iterations=192)
    model.mix_v2=dict(cfg.mix_v2)
    return model,cfg,contact


def training_manifest():
    value=base.training_manifest()
    value.update(version=VERSION,volume_collision_v53=True,
        collision_geometry='V52 skin regions plus torso/pelvis/thigh/shin capsules',
        direct_root_collision='detached body offsets placed at predicted XZ root; volume clearance plus bounded horizontal escape direction',
        sampling_recovery='same predicted gait clock; relocate complete support anchors, continuous existing swing transitions',
        new_gait_events=0,final_postprocess=False,cma=False,
        guide_final_iterations=192,quality_gate='absolute per-person thresholds, separately from accepting a local improvement')
    return value


if __name__=='__main__':
    from mix.motion.train import main
    main(backend=sys.modules[__name__])
