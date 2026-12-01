"""Fresh V46-data MIX training with V43 task transfer and light foot stability."""
import sys

from mix.motion import train_support as base
from mix.motion import setup as constructors
from model.motion import ContactSupportModel, SETTINGS as CONTACT
from mix.motion.stability import EXTRA as STABILITY
from mix.motion.idle_stability import EXTRA as IDLE, SETTINGS as IDLE_SETTINGS
from mix.motion.task_transfer import BANK, RELAX, TaskClipPrior
from mix.motion.foot_stability import EXTRA as FEET, SETTINGS as FOOT_SETTINGS
from mix.motion.foot_stability import policy_manifest as foot_policy_manifest
from utils.io import ROOT, sha256

VERSION = 'mix_round3_flatfoot_v47_from_scratch'
WATCH, schedule_key, update, validate = base.WATCH, base.schedule_key, base.update, base.validate


def setup(output, epochs, contact_checkpoint):
    model, cfg, contact = constructors.setup(output, epochs, contact_checkpoint,
        model_class=ContactSupportModel, config_overrides=dict(
            mix_v2=dict(CONTACT), support_training_v3_enabled=True,
            sampling_support_guidance_v3=True, stability_v4_enabled=True,
            sampling_stability_v4=True, idle_support_stability_v42=True,
            disable_legacy_predicted_support_losses=True,
            repair_v11_enabled=False, arm_contact_guard_scope='expanded_v22',
            task_transfer_v43=True, task_transfer_bank=str(BANK),
            task_transfer_bank_sha256=sha256(BANK),
            foot_stability_v47_enabled=True, foot_stability_v47_settings=dict(FOOT_SETTINGS)))
    model.task_transfer_prior_v43 = TaskClipPrior(path=BANK)
    cfg.training_stage = VERSION
    cfg.dataset_body_repair = 'whole_sequence_flatfoot_v46'
    return model, cfg, contact


def training_manifest():
    value = base.training_manifest()
    value['additional_losses'] += [*STABILITY, *IDLE, 'v43_task_clip_transfer_loss', *FEET]
    value.update(version=VERSION, from_scratch=True,
        motion_checkpoint_loaded=None, amp_checkpoint_loaded=None,
        optimizer_initialization='fresh AdamW; base lr1e-4; 5epoch warmup',
        core_frames_unchanged=False, core_frame_timing_unchanged=True,
        core_body_overlay='whole_sequence_flatfoot_v46',
        expected_core_cache=str(ROOT/'output/mix_result/motion/cache_flatfoot_teacher/core'),
        official_test_used=False, foot_stability_v47_settings=dict(FOOT_SETTINGS),
        foot_stability_loss_policy=foot_policy_manifest(),
        foot_articulation_policy='retain existing empirical local limits; do not enlarge to fit extreme repaired ankle twists',
        task_transfer_enabled=True, task_transfer_bank=str(BANK),
        task_transfer_bank_sha256=sha256(BANK),
        task_transfer_method='frozen conditional OMOMO train clip exemplar prior',
        task_transfer_scope='CORE both actors, GT/Pred rollouts; full OMOMO single-slot alternating supervision',
        relaxed_pred_pose_losses=list(RELAX), exact_pose_weight_floor=.75,
        idle_support_settings=IDLE_SETTINGS,
        sampling_guidance_version='idle_support_v42_with_stability_v4_and_support_v3',
        additional_training_geometry_decodes=0, additional_rollouts=0,
        sampling_guidance_enabled=True, postprocessing=False, cma=False)
    return value


if __name__ == '__main__':
    from mix.motion.train import main
    main(backend=sys.modules[__name__])
