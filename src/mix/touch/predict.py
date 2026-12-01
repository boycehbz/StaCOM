import numpy as np

import torch

from mix.touch.conditioning import build_fixed_condition

@torch.no_grad()
def infer(model, condition, device, threshold=.5):
    if not 0 < threshold < 1:
        raise ValueError('threshold must be in (0,1)')
    model.eval()
    data = {key: torch.from_numpy(value).unsqueeze(0).to(device) for key, value in condition.items()}
    output = model(data)
    if not all(torch.isfinite(value).all() for value in output.values()):
        raise RuntimeError('Nonfinite inference result')
    points = output['pred_contact_points'][0].cpu().numpy().astype(np.float32)
    probability = output['pred_contact_valid'][0].cpu().numpy().astype(np.float32)
    valid = (probability > threshold).astype(np.float32)
    return dict(points=points * valid[..., None], points_unmasked=points, probability=probability,
                valid=valid, logits=output['pred_contact_logits'][0].cpu().numpy(),
                fixed_local_point=output['fixed_local_point'][0].cpu().numpy())
