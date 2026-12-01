import torch

def clip_joint_gradients(model, max_norm=1.):
    """Separate clipping prevents large valid gradients from scaling point updates."""
    point = [p for n, p in model.base.named_parameters() if not n.startswith('valid_head.')]
    valid = list(model.base.valid_head.parameters()) + list(model.valid_branch.parameters())
    point_norm = torch.nn.utils.clip_grad_norm_(point, max_norm)
    valid_norm = torch.nn.utils.clip_grad_norm_(valid, max_norm)
    return {'point': point_norm, 'valid': valid_norm,
            'total': torch.sqrt(point_norm.square()+valid_norm.square())}
