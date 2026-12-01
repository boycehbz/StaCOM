import numpy as np

import torch

def enabled(model):
    cfg = getattr(model, 'joint_sparse_plan_settings', {})
    return cfg.get('root_vertical_no_step_enabled', True) and cfg.get('root_vertical_stance_weight', 0.) > 0

@torch.no_grad()
def detect(truth, valid, fps, cfg):
    """Sustained signed world-Y motion, insensitive to small walking bobs.

    Decisions are immutable GT evidence. Invalid gaps and direction reversals
    split runs; a short almost-flat gap can join two runs of the SAME direction.
    """
    h = truth[:, :, 0, 1].detach().float().cpu().numpy()
    v = valid.detach().bool().cpu().numpy()
    phase = np.zeros(v.shape, np.int64)
    width = max(1, round(cfg.get('root_vertical_smooth_s', .1) * fps))
    radius = width // 2
    minimum = max(2, round(cfg.get('root_vertical_duration_s', .25) * fps))
    speed = cfg.get('root_vertical_speed_mps', .03) / fps
    excursion = cfg.get('root_vertical_excursion_m', .06)
    gap = max(0, round(cfg.get('root_vertical_gap_s', .067) * fps))
    records = []
    for b in range(len(h)):
        edges = np.diff(np.r_[False, v[b], False].astype(int))
        for lo, hi in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
            if hi-lo <= minimum:
                continue
            values = h[b, lo:hi]
            sm = np.array([values[max(0,i-radius):min(len(values),i+radius+1)].mean() for i in range(len(values))])
            delta = np.diff(sm)
            sign = np.where(delta > speed, 1, np.where(delta < -speed, -1, 0))
            i = 0
            while i < len(sign):
                if sign[i] != 0:
                    i += 1; continue
                j = i
                while j < len(sign) and sign[j] == 0: j += 1
                if i > 0 and j < len(sign) and j-i <= gap and sign[i-1] == sign[j]:
                    sign[i:j] = sign[i-1]
                i = j
            i = 0
            while i < len(sign):
                j = i+1
                while j < len(sign) and sign[j] == sign[i]: j += 1
                if sign[i] and j-i >= minimum and abs(sm[j]-sm[i]) >= excursion:
                    phase[b, lo+i:lo+j+1] = sign[i]
                    records.append(dict(batch=b,start=int(lo+i),end=int(lo+j),direction='rise' if sign[i]>0 else 'descend',
                                        height_change_cm=float((sm[j]-sm[i])*100)))
                i = j
    phase = torch.as_tensor(phase, device=truth.device)
    return dict(mask=phase != 0, phase=phase, segments=records)

@torch.no_grad()
def relabel(model, target, data, native):
    """One consistent teacher for planning, retimed GT and rollout losses.

    Remove only training events conflicting with the requested vertical no-step
    phases. Preserve original side/time for retained events, never merge events
    across a bend into a long hovering step. The legacy book requires alternating
    sides; consecutive same-side events are explicitly audited and skipped.
    """
    if not getattr(model, 'joint_sparse_plan_settings', {}).get('root_vertical_no_step_enabled', True):
        if target.get('_root_vertical_stance', False):
            raise ValueError('Rebuild GT targets before releasing vertical no-step supervision')
        # Keep every original event/count/travel value. The explicit empty mask
        # lets the independent clock teacher use GT walking during bends too.
        return dict(target, _root_vertical_steps_allowed=True,
                    _root_vertical_mask=torch.zeros_like(data['frame_valid'], dtype=torch.bool),
                    _root_vertical_phase=torch.zeros_like(data['frame_valid']))
    if not enabled(model) or target.get('_root_vertical_stance', False):
        return target
    from mix.motion.gait.locomotion import world_points
    truth = world_points(native.detach(), data)
    evidence = detect(truth, data['frame_valid'], model.motion_fps, model.joint_sparse_plan_settings)
    result = {k:v.clone() if isinstance(v,torch.Tensor) else v for k,v in target.items()}
    removed = torch.zeros_like(target['count']); alternating = torch.zeros_like(removed)
    mapping = torch.full_like(target['start'], -1, dtype=torch.long)
    keys = ('start','peak','end','height','landing','censored')
    for b in range(len(native)):
        n = int(data['frame_valid'][b].sum())
        keep=[]; previous=None
        for k in range(int(target['count'][b])):
            a=max(0,min(n-1,int(torch.floor(target['start'][b,k]))))
            z=max(a,min(n-1,int(torch.ceil(target['end'][b,k]))))
            side=int((target['first'][b]+k)%2)
            if evidence['mask'][b,a:z+1].any():
                removed[b]+=1;continue
            if side == previous:
                alternating[b]+=1;continue
            keep.append(k);previous=side
        for key in keys:result[key][b].zero_()
        result['count'][b]=len(keep)
        result['first'][b]=int((target['first'][b]+keep[0])%2) if keep else 0
        for i,k in enumerate(keep):
            mapping[b,i]=k
            for key in keys:result[key][b,i]=target[key][b,k]
    # Count/path budgets must not demand walking through the no-step interval.
    root=truth[:,:,0]
    pairs=data['frame_valid'][:,1:].bool() & data['frame_valid'][:,:-1].bool()
    pairs &= ~evidence['mask'][:,1:] & ~evidence['mask'][:,:-1]
    travel=((root[:,1:,[0,2]]-root[:,:-1,[0,2]]).norm(dim=-1)*pairs).sum(1)
    changed=(removed+alternating)>0
    result['travel']=torch.where(changed,torch.minimum(target['travel'],travel),target['travel'])
    result['travel']=torch.where(changed & (result['count']==0),torch.zeros_like(result['travel']),result['travel'])
    result.update(_root_vertical_stance=True,_root_vertical_mask=evidence['mask'],
        _root_vertical_phase=evidence['phase'],_root_vertical_removed=removed,
        _root_vertical_alternation_removed=alternating,_root_vertical_original_count=target['count'].clone(),
        _root_vertical_mapping=mapping)
    model.last_root_vertical_target_audit=dict(segments=evidence['segments'],selected_frames=int(evidence['mask'].sum()),
        original_count=target['count'].tolist(),retained_count=result['count'].tolist(),
        overlap_removed=removed.tolist(),alternation_removed=alternating.tolist())
    return result

def loss(model, plan, target, truth, valid):
    table=plan['book_table']
    if not enabled(model):return table['start'].sum()*0
    mask=target.get('_root_vertical_mask')
    if mask is None:
        raise ValueError('Vertical stance requires the canonical GT teacher; refusing conflicting old labels')
    from mix.motion.gait.vertical_plan import enabled as v2_enabled, selected_overlap
    if v2_enabled(model):
        return selected_overlap(model, table, mask, valid)
    t=torch.arange(valid.shape[1],device=truth.device,dtype=truth.dtype)[None,:,None]
    occupied=((torch.sigmoid((t-table['start'][:,None])/1.25)-torch.sigmoid((t-table['end'][:,None])/1.25))
              *table['active_probability'][:,None]).sum(-1)
    weight=mask.to(occupied)*valid
    cost=(torch.log1p(occupied.clamp_min(0))*weight).sum()/weight.sum().clamp_min(1)
    model.last_root_vertical_stance_metrics=dict(frames=int(weight.sum()),loss=float(cost.detach()),
        swing_probability=float((occupied.detach()*weight).sum()/weight.sum().clamp_min(1)))
    return cost
