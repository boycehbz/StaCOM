"""Fresh MIX constructors, with a required new mixed-contact dependency."""
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from model.motion import MixedMotionModel
from mix.paths import SOURCE_ROOT
from utils.io import sha256


def setup(output, epochs, contact_checkpoint, fps=15., device='cuda:0',
          model_class=MixedMotionModel, config_overrides=None):
    from mix.paths import rebase
    from mix.training_metadata import names
    CONFIG = SOURCE_ROOT/'configs/motion_base.json'
    from utils.body import HandSMPLXModel
    from mix.motion.objectives.training_collision import configure_model
    from mix.motion.objectives.posture_constraints import WEIGHTS
    from mix.motion.pair.natural_arm import install, TRAIN_WEIGHTS
    from mix.motion.priors import build_arm_union
    from mix.motion.pair.coupled_generation import enable
    from mix.motion.pair.training_schedule import configure
    from mix.motion.pair.training_compute import configure as compute
    from mix.motion.pair.root_workspace import enable as root_enable
    from mix.motion.objectives.constraint_completion import enable as complete
    contact_checkpoint = Path(contact_checkpoint).resolve()
    if not contact_checkpoint.is_file():
        raise FileNotFoundError('Mixed contact checkpoint required: '+str(contact_checkpoint))
    cfg = SimpleNamespace(**rebase(names(json.loads(CONFIG.read_text()), reverse=True)))
    cfg.output = str(Path(output).resolve())
    cfg.epochs, cfg.experiment_name = epochs, Path(output).name
    cfg.initial_checkpoint = cfg.resume = None
    cfg.initialization = dict(mode='from_scratch', motion_weights_loaded=False, amp_weights_loaded=False)
    cfg.contact_checkpoint = str(contact_checkpoint)
    cfg.lr, cfg.validation_sampling_steps = 1e-4, 20
    cfg.motion_fps = float(fps)
    cfg.absolute_ground_enabled = True
    cfg.freeze_step_planner = False
    cfg.posture_v12_enabled = True
    cfg.posture_v12_weights = dict(WEIGHTS)
    cfg.amp_revised_enabled, cfg.amp_revised_weight = True, 2.
    cfg.gait_amp_epoch_origin = 0
    cfg.amp_revised_statistics_root = str(Path(output).parent/'cache'/'amp_statistics_mix15')
    cfg.amp_v12_scope = 'body_joints_1_to_21; root_shape_fingers_detached; planner_gradient_protected'
    prior = build_arm_union()
    cfg.natural_arm_v18_enabled, cfg.natural_arm_v18_refine = True, False
    cfg.natural_arm_prior_path, cfg.natural_arm_prior_sha256 = str(prior), sha256(prior)
    cfg.natural_arm_v18_weights = dict(TRAIN_WEIGHTS)
    cfg.arm_contact_gradient_protection = True
    for key, value in (config_overrides or {}).items():
        setattr(cfg,key,value)
    model = model_class(smpl_model=HandSMPLXModel(device, cfg.smpl_model_path),
        frame_length=cfg.frame_length, config=cfg).to(device)
    configure_model(model, cfg)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(not name.startswith('smpl.'))
    model.event_book_head.side_residual.requires_grad_(False)
    template = torch.load(Path(cfg.motion_stats_dir)/'double_train_gait_templates.pt', map_location='cpu', weights_only=False)
    if template.get('split') != 'train':
        raise ValueError('Gait templates must be train-only')
    model.gt_gait_template_bank = template
    install(model, cfg)
    enable(model, cfg)
    configure(model, cfg, 'complete8_v35')
    compute(model, cfg, 8, 1)
    root_enable(model, cfg)
    complete(model, cfg)
    cfg.training_stage = 'mix_v1_core4d_omomo_complete_v35_from_scratch'
    cfg.mix_actor_supervision = 'core_both; omomo_one_observed_actor_rotates_every_exposure'
    cfg.mix_physical_fps = fps
    contact = dict(path=str(contact_checkpoint), sha256=sha256(contact_checkpoint),
        source='mix_touch_completed', labels_cm=10)
    return model, cfg, contact
