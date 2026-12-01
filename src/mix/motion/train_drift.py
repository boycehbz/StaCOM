"""Matched short continuation of V49; no V50/V51 or new data preprocessing."""
import os
import sys
from mix.motion import train_repair as base
from mix.motion.drift_training import EXTRA

VERSION = 'v49_drift_repair_short'
WATCH, schedule_key, update, validate = base.WATCH, base.schedule_key, base.update, base.validate


def setup(output, epochs, contact_checkpoint):
    model, cfg, contact = base.setup(output, epochs, contact_checkpoint)
    enabled = os.environ.get('MIX_V49_DRIFT_CONTROL') != '1'
    for key, value in dict(drift_training_v49=enabled, drift_guidance_v49=True).items():
        setattr(model, key, value); setattr(cfg, key, value)
    cfg.training_stage = VERSION if enabled else 'v49_drift_control_short'
    return model, cfg, contact


def training_manifest():
    value = base.training_manifest()
    enabled = os.environ.get('MIX_V49_DRIFT_CONTROL') != '1'
    value.update(version='v49_drift_repair', drift_training_v49=enabled,
        drift_guidance_v49=True, additional_training_geometry_decodes=0,
        additional_rollouts=0, planner_feedback='detached execution-error weighted recorded phase and count labels',
        support_execution='per actor and foot: full agreed support segment drift, excess path, pelvis-foot allowance')
    if enabled:
        value['additional_losses'] += list(EXTRA)
    return value


if __name__ == '__main__':
    from mix.motion.train import main
    main(backend=sys.modules[__name__])
