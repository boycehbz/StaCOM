import torch

from mix.motion.pair_dataset import collate_pairs

def to_device(pair):
    data = collate_pairs([pair])
    return {k:v.cuda() if torch.is_tensor(v) else v for k,v in data.items()}

def targets(data):
    return {k:data['event_target_'+k].detach() for k in
            ('count','first','start','peak','end','landing','height','censored','travel')}
