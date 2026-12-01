import json

from pathlib import Path

from types import SimpleNamespace

import torch

from utils.io import ROOT,sha256,write_json,now

from mix.motion.pair_config import CACHE

from model.planner import StructuredDoubleMotionModel,MODEL_VERSION

from utils.body import HandSMPLXModel

from mix.motion.objectives.training_collision import configure_model

CONFIG=ROOT/'double_motion_model_result/round10_double_v10_ground_cached_20261104_r1/model_config.json'

CONTACT=ROOT/'touch_model_fixed_double/dependencies/double_touch_release_v6_context_short_r1/best.pkl'

CONTACT_SHA='d6bef1e1da43bdfe86c07e455d519606b479a0b18685a604f29f4e81d93e8c7f'

def setup(output,epochs,device='cuda:0'):
    cfg=SimpleNamespace(**json.loads(CONFIG.read_text()))
    cfg.output=str(output.resolve());cfg.epochs=epochs;cfg.experiment_name='double_round1'
    cfg.initial_checkpoint=None;cfg.resume=None;cfg.initialization=dict(mode='from_scratch',motion_weights_loaded=False)
    cfg.contact_checkpoint=str(CONTACT);cfg.motion_cache_root=str(CACHE)
    cfg.lr=1e-4;cfg.validation_sampling_steps=20;cfg.absolute_ground_enabled=True
    cfg.repair_v11_enabled=True;cfg.freeze_step_planner=False
    cfg.diagnostic_temporal_smoothing_sigma_frames=1.;cfg.diagnostic_contact_retention=True
    cfg.training_stage='double_round1_from_scratch'
    cfg.contact_quality_acknowledgment='Frozen Pred005 contact model selected by user; contact labels 10cm'
    model=StructuredDoubleMotionModel(smpl_model=HandSMPLXModel(device,cfg.smpl_model_path),
        frame_length=cfg.frame_length,config=cfg).to(device)
    configure_model(model,cfg)
    # Previous classes freeze feature encoders for fine-tuning. A fresh run
    # must learn ALL neural encoders, partner attention and root/step heads.
    for name,param in model.named_parameters():param.requires_grad_(not name.startswith('smpl.'))
    bank=Path(cfg.motion_stats_dir)/'double_train_gait_templates.pt'
    template=torch.load(bank,map_location='cpu',weights_only=False)
    if template.get('split')!='train':raise ValueError('Gait bank must be train-only')
    model.gt_gait_template_bank=template
    if sha256(CONTACT)!=CONTACT_SHA:raise ValueError('Contact dependency changed')
    return model,cfg,dict(path=str(CONTACT),sha256=CONTACT_SHA,epoch=5,training_epochs=12,smoke=True)
