from torch.utils.data import Dataset, default_collate

def collate_pairs(pairs):
    if any(len(pair) != 2 for pair in pairs):
        raise ValueError('Each item must contain both people')
    batch = default_collate([person for pair in pairs for person in pair])
    batch['_paired_people'] = True
    return batch
