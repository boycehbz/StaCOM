import math

import torch

import torch.nn.functional as F

from utils.body import palm_frames

from utils.distance import query_distance, collision_values

def init_hand_fit(model, config):
    model.hand_fit_enabled=bool(getattr(config,'hand_fit_enabled',False))
    defaults=dict(hand_fit_tolerance_m=.025,hand_fit_preferred_gap_m=.005,
                  hand_fit_near_weight=.02,hand_penetration_tolerance_m=.001,
                  hand_fit_max_angle_deg=45.)
    for name,default in defaults.items():
        value=float(getattr(config,name,default))
        if not math.isfinite(value) or value<0:raise ValueError(name)
        setattr(model,name,value)
    if not (0<model.hand_fit_preferred_gap_m<model.hand_fit_tolerance_m
            and model.hand_penetration_tolerance_m<model.hand_fit_preferred_gap_m
            and 0<model.hand_fit_max_angle_deg<90 and model.hand_fit_near_weight<=.1):
        raise ValueError('Invalid hand fitting tolerances')

def band_energy(distance, tolerance=.025, preferred=.005, near_weight=.02):
    # Continuous gradient at the acceptance boundary; weak attraction inside
    # the band favours a small exterior clearance rather than exact zero.
    return torch.relu(distance-tolerance).square()+near_weight*torch.relu(distance-preferred).square()

def fit_mask(distance, side, alignment, penetration, known, normal_valid,
             tolerance=.025, penetration_tolerance=.001, max_angle=45.):
    return ((distance<=tolerance)&(side>=-penetration_tolerance)
            &(alignment>=math.cos(math.radians(max_angle)))
            &(penetration<=penetration_tolerance)&known&normal_valid)

def hand_fit_state(model, vertices, native, data):
    target=data['contact_points'].squeeze(2)
    source_normal=data['contact_normals'].squeeze(2)
    normal=F.normalize(source_normal,dim=-1)
    patch_points=[];patch_distance=[];side=[];energy=[]
    for h in range(2):
        patch=vertices[:,:,getattr(model.sparse_hands,'palm_'+str(h))]
        distances=(patch-target[:,:,h,None]).norm(dim=-1)
        k=min(8,patch.shape[2])
        selected=distances.detach().topk(k,largest=False).indices
        points=patch.gather(2,selected[...,None].expand(-1,-1,-1,3))
        distance=(points-target[:,:,h,None]).norm(dim=-1)
        patch_points.append(points.mean(2));patch_distance.append(distance.amax(-1))
        side.append(((points-target[:,:,h,None])*normal[:,:,h,None]).sum(-1).amin(-1))
        energy.append(band_energy(distance,model.hand_fit_tolerance_m,model.hand_fit_preferred_gap_m,
                                  model.hand_fit_near_weight).mean(-1))
    signed,reliable=query_distance(vertices,data)
    penetration=torch.stack([torch.relu(-signed[:,:,model.sparse_hands.side==h]).amax(-1) for h in range(2)],-1)
    known=torch.stack([reliable[:,:,model.sparse_hands.side==h].all(-1) for h in range(2)],-1)
    facing=palm_frames(native)[...,2]*model.palm_normal_sign[None,None,:,None]
    alignment=-(facing*normal).sum(-1)
    point=torch.stack(patch_points,2);distance=torch.stack(patch_distance,-1);side=torch.stack(side,-1)
    normal_valid=source_normal.norm(dim=-1)>.5
    # Penetrating or sign-uncertain hands are trained to escape / retain their
    # learned pose; contact attraction cannot compete by pulling them deeper.
    can_pull=(penetration<=model.hand_penetration_tolerance_m)&known&normal_valid
    energy=torch.stack(energy,-1)
    # Stop the inward gradient without dropping its value: otherwise the
    # model could lower the loss simply by entering the object/uncertain band.
    reach=torch.where(can_pull,energy,energy.detach())
    orient=torch.relu(math.cos(math.radians(model.hand_fit_max_angle_deg))-alignment).square()*normal_valid
    fit=fit_mask(distance,side,alignment,penetration,known,normal_valid,
                 model.hand_fit_tolerance_m,model.hand_penetration_tolerance_m,model.hand_fit_max_angle_deg)
    return dict(point=point,distance=distance,side=side,alignment=alignment,penetration=penetration,
                known=known,normal_valid=normal_valid,reach=reach,orientation=orient,basic_fit=fit,
                signed=signed,reliable=reliable)

def swept_hand_depth(model, vertices, data, state=None):
    from mix.motion.gait.interaction_losses import add_swept_depth
    if state is None:
        depth,_=collision_values(vertices,data,tolerance=model.hand_penetration_tolerance_m)
    else:
        depth=torch.relu(-state['signed']-model.hand_penetration_tolerance_m)*state['reliable']
    depth=add_swept_depth(depth,vertices,data,tolerance=model.hand_penetration_tolerance_m)
    return torch.stack([depth[:,:,model.sparse_hands.side==h].amax(-1) for h in range(2)],-1)

def fitting_metrics(model, state, active, audit):
    count=active.sum().clamp_min(1)
    exact_safe=torch.zeros_like(active,dtype=torch.bool)
    if audit['exact_checked']:
        for b,row in enumerate(audit['exact_per_sequence']):
            depth=torch.as_tensor(row['hand_frame_depth_by_side'],device=active.device)
            uncertain=torch.as_tensor(row['hand_uncertain_frames_by_side'],device=active.device)
            exact_safe[b]=(depth<=model.hand_penetration_tolerance_m)&~uncertain
    fit=state['basic_fit']&exact_safe
    rate=lambda mask:float((mask*active).sum()/count)
    return dict(contact_fit_tolerance_m=model.hand_fit_tolerance_m,
                contact_basic_fit_rate=rate(fit),
                contact_patch_within_2_5cm_rate=rate(state['distance']<=model.hand_fit_tolerance_m),
                contact_palm_facing_rate=rate(state['alignment']>=math.cos(math.radians(model.hand_fit_max_angle_deg))),
                contact_patch_distance_m=float((state['distance']*active).sum()/count),
                contact_fit_excess_m=float((torch.relu(state['distance']-model.hand_fit_tolerance_m)*active).sum()/count),
                contact_fit_near_m=float((torch.relu(state['distance']-model.hand_fit_preferred_gap_m)*active).sum()/count),
                contact_hand_penetrating_rate=rate(state['penetration']>model.hand_penetration_tolerance_m),
                contact_hand_unknown_rate=rate(~state['known']),
                contact_exact_hand_safe_rate=rate(exact_safe)),fit

@torch.no_grad()
def prepare_supervision(model, data, gt=None):
    """Revalidate cached pseudo poses after temporal smoothing, once per batch.

    Existing immutable GT/coordinate caches remain intact. Only sparse hands
    are decoded, without autograd; forward and rollout share the new masks.
    This is a conservative grid screen, not the exact inference audit.
    """
    if not getattr(model,'hand_fit_enabled',False) or data.get('_hand_fit_screened',False):return
    from mix.motion.gait.hand_screen_cache import read_hand_screen,save_hand_screen
    if read_hand_screen(data):return
    original_grasp=data['grasp_valid'].detach().clone()
    if gt is None:gt=model._encode_motion(data)
    vertices,native=model.sparse_hands(model.smpl,gt)
    state=hand_fit_state(model,vertices,native,data)
    safe=(state['penetration']<=model.hand_penetration_tolerance_m)&state['known']
    safe &= swept_hand_depth(model,vertices,data,state)<=1e-7
    # A swept interval also invalidates its second endpoint's pose label.
    if safe.shape[1]>1:safe[:,1:] &= safe[:,:-1].clone()
    active=data['contact_valid'].squeeze(2)>.5
    hand_ok=safe&(~active|state['basic_fit'])
    td=state['signed'][:,:,model.hand_tip_sparse_indices].reshape(*gt.shape[:2],2,5).abs()
    supported=(td[...,0]<=model.hand_fit_tolerance_m)&((td[...,1:]<=model.hand_fit_tolerance_m).sum(-1)>=2)
    tips=vertices[:,:,model.hand_tip_sparse_indices].reshape(*gt.shape[:2],2,5,3)
    directions=F.normalize(tips-data['contact_points'].squeeze(2)[...,None,:],dim=-1)
    opposed=((directions[...,0,None,:]*directions[...,1:,:]).sum(-1)<-.2).sum(-1)>=2
    data['hand_fit_pseudo_counts']=torch.stack((data['grasp_valid'].sum(),
        (data['grasp_valid']*hand_ok*supported*opposed).sum()))
    data['hand_label_valid']=data['hand_label_valid']*hand_ok*(~active|(supported&opposed))
    data['wrist_label_valid']=data['wrist_label_valid']*hand_ok
    data['grasp_valid']=data['grasp_valid']*hand_ok*supported*opposed
    data['_hand_fit_screened']=True
    save_hand_screen(data,original_grasp)

def wrist_target_mean(error, data, order=0):
    """Average per-joint errors, excluding rejected wrist targets/intervals."""
    mask=torch.ones_like(error)
    wrist=data['wrist_label_valid']
    if order>=1:wrist=wrist[:,1:]*wrist[:,:-1]
    if order>=2:wrist=wrist[:,1:]*wrist[:,:-1]
    mask[...,-2:]=wrist
    return (error*mask).sum(-1)/mask.sum(-1).clamp_min(1)
