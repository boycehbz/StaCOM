import torch

from torch import nn

from model.contact_points import FixedContactModel

from model.contact_timing import FixedTemporalValidModel

from utils.storage import SLOTS, sha256

MODEL_VERSION = 'fixed_temporal_double_v1'

class DoubleFixedContactModel(nn.Module):
    def __init__(self, base_config=None, hidden_dim=128, fps=30.0, release_context=False):
        super().__init__()
        base_config = dict(base_config or {})
        if 'num_hands' in base_config and base_config['num_hands'] != 4:
            raise ValueError('Double contact requires exactly four hand queries')
        base_config['num_hands'] = 4
        self.config = dict(base_config=base_config, hidden_dim=hidden_dim, fps=fps)
        self.network = FixedTemporalValidModel(
            FixedContactModel(**base_config), hidden_dim=hidden_dim, fps=fps,
            freeze_base=False, isolate_valid_gradients=True)
        if release_context:
            from model.contact_release import ContextualValidHead
            self.network.valid_branch=ContextualValidHead(self.network.feature_dim,hidden_dim)
            self.config['release_context']=True

    def forward(self, data):
        output = self.network(data)
        b, t = data['obj_pose'].shape[:2]
        for key in ('pred_point_logits', 'pred_point_prob'):
            output[key] = output[key].reshape(b, 2, 2, -1)
        output['fixed_local_point'] = output['fixed_local_point'].reshape(b, 2, 2, 3)
        output['pred_contact_points'] = output['pred_contact_points'].reshape(b, t, 2, 2, 3)
        for key in ('pred_contact_logits', 'pred_contact_valid'):
            output[key] = output[key].reshape(b, t, 2, 2)
        return output

def load_checkpoint(path, device='cpu'):
    from mix.training_metadata import unpack_checkpoint
    checkpoint = unpack_checkpoint(torch.load(path, map_location='cpu', weights_only=False))
    if checkpoint.get('model_version') != MODEL_VERSION or checkpoint.get('slot_order') != SLOTS:
        raise ValueError('Expected a versioned double-person checkpoint with explicit slot order')
    model = DoubleFixedContactModel(**checkpoint['model_config'])
    model.load_state_dict(checkpoint['model'], strict=True)
    return model.to(device).eval(), checkpoint
