import torch

import torch.nn.functional as F

PAIRS = ((0, 0), (1, 0), (2, 0), (0, 1), (0, 2))

def table(reference):
    return torch.tensor(PAIRS, device=reference.device, dtype=torch.long)

def distribution(logits):
    states = table(logits)
    scores = logits[..., 0, states[:, 0]] + logits[..., 1, states[:, 1]]
    p = scores.softmax(-1)
    encoding = F.one_hot(states, 3).to(logits)
    soft = torch.einsum('...k,ksc->...sc', p, encoding)
    chosen = p.argmax(-1)
    hard = encoding[chosen]
    # Every consumer sees the same legal categorical decision in its forward
    # pass, and receives derivatives of the smooth joint distribution.
    state = hard + (soft - soft.detach())
    return dict(state=state, joint_logits=scores, joint_probability=p,
                soft_state=soft, joint_index=chosen)

def labels(log_scores):
    result = distribution(log_scores)
    return table(log_scores)[result['joint_index']].detach()

def nine_probability(p):
    index = p.new_tensor((0, 3, 6, 1, 2), dtype=torch.long)
    return p.new_zeros(*p.shape[:-1], 9).scatter(-1, index.expand_as(p), p)

def prediction_terms(logits, target_labels, valid, settings):
    from mix.motion.gait.gait_head_repair import cycle_statistics
    if settings.continuous_events:
        from mix.motion.gait.gait_continuity import distribution as continuous_distribution
        plan = continuous_distribution(logits,valid,settings.continuous_events_version)
    else:
        plan = distribution(logits)
    p, scores, soft = plan['joint_probability'], plan['joint_logits'], plan['soft_state']
    states = table(logits)
    matches = (target_labels[..., None, :] == states).all(-1)
    if not matches.any(-1)[valid.bool()].all():
        raise ValueError('Exclusive gait supervision received an illegal GT pair')
    ids = matches.to(torch.long).argmax(-1)
    target = F.one_hot(ids, 5).to(logits).detach()
    truth = F.one_hot(target_labels, 3).to(logits).detach()
    mask = valid.to(logits)
    counts = (target * mask[..., None]).sum((0, 1))
    costs = -(target * scores.log_softmax(-1) * mask[..., None]).sum((0, 1)) / counts.clamp_min(1)
    classification = (costs * (counts > 0)).sum() / (counts > 0).sum().clamp_min(1)
    hard = F.one_hot(plan['joint_index'], 5).to(logits)
    straight = hard + (p - p.detach())
    length = mask.sum(1).clamp_min(1)
    target_cycles = cycle_statistics(truth, mask, nine_probability(target)).detach()
    occupancy = logits.sum()*0
    transition = logits.sum()*0
    cycles = logits.sum()*0
    alternations = logits.sum()*0
    encoding = F.one_hot(states, 3).to(logits)
    for prob, strength in ((straight, 1.), (p, .25)):
        actual = (prob * mask[..., None]).sum(1) / length[:, None]
        expected = (target * mask[..., None]).sum(1) / length[:, None]
        occupancy = occupancy + strength * ((actual-expected)/.15).square().mean()
        pairs = []
        for lag in (1, 3, 6, 12, 24):
            if logits.shape[1] <= lag: continue
            pair = mask[:, :-lag] * mask[:, lag:]
            denom = pair.sum(1).clamp_min(1)[:, None, None]
            def matrix(q):
                return torch.einsum('bti,btj,bt->bij', q[:, :-lag], q[:, lag:], pair)/denom
            pairs.append(((matrix(prob)-matrix(target))/.1).square().mean())
        if pairs:
            transition = transition + strength*torch.stack(pairs).mean()
        marginals = torch.einsum('btk,ksc->btsc', prob, encoding)
        count = cycle_statistics(marginals, mask, nine_probability(prob))
        cycles = cycles + strength*((count[:, :2]-target_cycles[:, :2])/2).square().mean()
        alternations = alternations + strength*((count[:, 2]-target_cycles[:, 2])/2).square().mean()
    total = (classification + settings.occupancy*occupancy + settings.transition*transition
             + settings.complete_cycles*cycles + (settings.complete_alternations+settings.exchange)*alternations)
    event=logits.sum()*0
    if settings.continuous_events:
        from mix.motion.gait.gait_continuity import event_loss
        event=event_loss(p,target,mask)
        total=total+settings.event_weight*event
    penalties=dict(short_state=logits.sum()*0,path_consistency=logits.sum()*0)
    if settings.continuous_events and settings.continuous_events_version==3:
        from mix.motion.gait.alternating_gait import raw_penalties
        penalties=raw_penalties(logits,valid,plan['joint_index'])
        total=total+settings.short_state_weight*penalties['short_state']+settings.path_consistency_weight*penalties['path_consistency']
    return dict(total=total, **penalties, classification=classification, occupancy=occupancy,
                transition=transition, complete_cycles=cycles, complete_alternations=alternations,event=event)
