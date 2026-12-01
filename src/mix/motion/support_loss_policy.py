import torch

VERSION = 'recorded_support_only_v1'

DIRECT_DISABLED = ('v5_support_loss', 'v5_landing_loss',
                   'v5_stance_orientation_loss')

DISABLED = dict(direct=DIRECT_DISABLED, gt_rollout=DIRECT_DISABLED,
    pred_rollout=('raw23_support_loss', 'raw23_landing_loss',
        'raw35_stance_anchor_loss', 'raw35_stance_slide_loss',
        'raw35_sole_plan_loss', 'raw35_stance_orientation_loss'))

def apply(losses, kind, enabled=False):
    names = DISABLED[kind]
    if not enabled:
        return losses
    missing = set(names) - losses.keys()
    if missing:
        raise RuntimeError(f'Missing retired support objectives in {kind}: {sorted(missing)}')
    return {name: torch.zeros_like(value, requires_grad=False) if name in names else value
            for name, value in losses.items()}

def manifest():
    return dict(version=VERSION, enabled=True,
        disabled_by_branch={k:list(v) for k,v in DISABLED.items()},
        retained='planner supervision; recorded support/sole teachers; floor; contact; pose; collision; AMP',
        implementation='verified original inventory, constant zero before objective and gradient guards',
        inference_changed=False)
