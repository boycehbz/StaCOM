import torch

import torch.nn.functional as F

from mix.motion.gait.hand_fit import band_energy, hand_fit_state

from utils.distance import query_distance

from utils.hand_geometry import transform_points, motion_frame

def init_recovery(model, config):
    model.hand_recovery_enabled = bool(getattr(config, 'hand_recovery_enabled', False))
    model.hand_recovery_weak_grasp_weight = float(getattr(config, 'hand_recovery_weak_grasp_weight', .1))
    model.hand_recovery_clearance_m = float(getattr(config, 'hand_recovery_clearance_m', .005))
    if model.hand_recovery_enabled and not model.hand_fit_enabled:
        raise ValueError('Hand recovery requires exterior hand fitting')
    if not (0 < model.hand_recovery_weak_grasp_weight <= 1 and
            0 < model.hand_recovery_clearance_m <= model.hand_fit_tolerance_m):
        raise ValueError('Invalid recovery confidence or clearance')

def preserve_grasp_intent(data):
    """Preserve intent BEFORE strict cached label screening, never its pose."""
    if '_hand_recovery_grasp_intent' not in data:
        if data.get('_hand_fit_screened', False):
            raise ValueError('Recovery needs pre-screen grasp intent; prepare via prepare_hand_supervision')
        data['_hand_recovery_grasp_intent'] = data['grasp_valid'].detach().clone()

def grasp_weights(model, data):
    raw = data['_hand_recovery_grasp_intent']
    strict = data['grasp_valid']
    # Confidence does not normalize itself away in an all-weak batch.
    weight = strict + model.hand_recovery_weak_grasp_weight*(raw-strict).clamp_min(0)
    return raw, weight

def surface_recovery(points, data, fallback_normal, clearance, distance_query=query_distance):
    """Local surface projection targets with a differentiable point residual.

    Projection uses cached SDF gradients at detached probes (no second-order
    grid_sample backward). A flat grid uses the contact normal, or the nearest
    padded object-box face if no contact normal is available. The latter gives
    a deterministic escape direction, not an exact closest mesh point.
    """
    with torch.enable_grad():
        probe = points.detach().requires_grad_(True)
        sampled, known = distance_query(probe, data)
        gradient = torch.autograd.grad(sampled.sum(), probe, create_graph=False)[0]
    signed = sampled.detach()
    normal = gradient.detach()
    local = transform_points(points.detach(), motion_frame(data), data['obj_pose'])
    lo,hi = data['collision_lo'][:,None,None],data['collision_hi'][:,None,None]
    face = torch.cat((local-lo,hi-local),-1).argmin(-1)
    axis = face % 3
    local_box_normal = F.one_hot(axis,3).to(points)*torch.where(face<3,-1.,1.)[...,None]
    rotation = motion_frame(data)[...,:3,:3].transpose(-1,-2) @ data['obj_pose'][...,:3,:3]
    box_normal = torch.einsum('btij,btnj->btni',rotation,local_box_normal)
    fallback = torch.where((fallback_normal.norm(dim=-1)>.5)[...,None],fallback_normal,box_normal)
    normal = torch.where((normal.norm(dim=-1)>1e-6)[...,None],F.normalize(normal,dim=-1),F.normalize(fallback,dim=-1))
    # Reliable signed normals point outward. For ambiguous signs, move away
    # from the surface on the current side; at zero choose the positive side.
    away = torch.where((known | (signed>=0))[...,None],normal,-normal)
    distance = torch.where(known,signed,signed.abs())
    amount = torch.relu(clearance-distance)
    target = (points.detach()+amount[...,None]*away).detach()
    error = (points-target).square().sum(-1)
    return dict(error=error,signed=signed,known=known,normal=away,target=target,
                active=amount>0,flat_normal=(gradient.detach().norm(dim=-1)<=1e-6))

def per_hand(model, value):
    # All offending vertices get a gradient, not only the deepest vertex.
    return torch.stack([value[:,:,model.sparse_hands.side==h].mean(-1)+
                        value[:,:,model.sparse_hands.side==h].amax(-1) for h in range(2)],-1)

def interval_recovery(model, vertices, data):
    """Quarter samples in object coordinates, matching the existing sweep.

    Rigid object motion must not create artificial crossings. This is a
    discretized relative trajectory, not continuous collision detection.
    """
    result=vertices.new_zeros(*vertices.shape[:2],2)
    if vertices.shape[1]<2:
        return result
    local=transform_points(vertices,motion_frame(data),data['obj_pose'])
    sliced={k:(v[:,:-1] if k in ('obj_pose','motion_frame','frame_valid') else v)
            for k,v in data.items()}
    pair=data['frame_valid'][:,1:]*data['frame_valid'][:,:-1]
    normals=F.normalize(data['contact_normals'].squeeze(2).detach(),dim=-1)[:,:-1,model.sparse_hands.side]
    values=[]
    for alpha in (.25,.5,.75):
        middle=(1-alpha)*local[:,:-1]+alpha*local[:,1:]
        middle=transform_points(middle,sliced['obj_pose'],motion_frame(sliced))
        state=surface_recovery(middle,sliced,normals,model.hand_recovery_clearance_m)
        values.append(per_hand(model,state['error'])*pair[...,None])
    return F.pad(torch.stack(values).mean(0),(0,0,0,1))

def recovery_state(model, vertices, native, data):
    base = hand_fit_state(model,vertices,native,data)
    target = data['contact_points'].squeeze(2).detach()
    normal = F.normalize(data['contact_normals'].squeeze(2).detach(),dim=-1)
    fallback = normal[:,:,model.sparse_hands.side]
    surface = surface_recovery(vertices,data,fallback,model.hand_recovery_clearance_m)
    recovery = per_hand(model,surface['error'])
    fit=[]
    for h in range(2):
        palm=vertices[:,:,getattr(model.sparse_hands,'palm_'+str(h))]
        delta=palm-target[:,:,h,None]
        nearest=delta.detach().norm(dim=-1).topk(min(8,palm.shape[2]),largest=False).indices
        delta=delta.gather(2,nearest[...,None].expand(-1,-1,-1,3))
        distance=delta.norm(dim=-1)
        side=(delta*normal[:,:,h,None]).sum(-1)
        exterior=torch.relu(model.hand_fit_preferred_gap_m-side).square()*base['normal_valid'][...,h,None]
        fit.append((band_energy(distance,model.hand_fit_tolerance_m,model.hand_fit_preferred_gap_m,
                                model.hand_fit_near_weight)+exterior).mean(-1))
    fit=torch.stack(fit,-1)
    penetrating=torch.stack([((surface['signed'][:,:,model.sparse_hands.side==h]<-model.hand_penetration_tolerance_m)
        &surface['known'][:,:,model.sparse_hands.side==h]).any(-1) for h in range(2)],-1)
    # Two live objectives: first leave reliable penetration, then fit the
    # exterior patch. Ambiguity never disables patch fitting for a whole hand.
    reach=torch.where(penetrating,recovery,fit+recovery)
    base.update(reach=reach,recovery=recovery,recovery_surface=surface,exterior_fit=fit)
    return base

def training_losses(model, vertices, native, data, t, state=None):
    state=recovery_state(model,vertices,native,data) if state is None else state
    active=data['contact_valid'].squeeze(2)*data['frame_valid'][...,None]
    time=model.time_weight(t)[:,None,None]
    reduce=lambda value,mask:(value*mask*time).sum()/mask.sum().clamp_min(1)
    # Endpoint and interval recovery retain all-vertex gradients, including
    # ambiguous thin surfaces; existing swept known-sign collision remains.
    from mix.motion.gait.hand_fit import swept_hand_depth
    collision=swept_hand_depth(model,vertices,data,state)
    recovery=state['recovery']+interval_recovery(model,vertices,data)
    tips=vertices[:,:,model.hand_tip_sparse_indices].reshape(*vertices.shape[:2],2,5,3)
    signed,known=query_distance(tips.flatten(2,3),data)
    signed=signed.reshape(*vertices.shape[:2],2,5);known=known.reshape_as(signed)
    surface=state['recovery_surface']
    tip_recovery=surface['error'][:,:,model.hand_tip_sparse_indices].reshape_as(signed)
    distance=torch.where(known,torch.relu(signed),signed.abs())
    tolerance=model.round8_contact_tolerance_m if getattr(model,'round8_enabled',False) else model.hand_fit_tolerance_m
    tip_error=band_energy(distance,tolerance,model.hand_fit_preferred_gap_m,model.hand_fit_near_weight)+tip_recovery
    # Each fingertip seeks its own object surface; no shared point collapse.
    # Recovery also covers other penetrating digits, not just the three contacts.
    grasp_error=tip_error[...,0]+tip_error[...,1:].topk(2,largest=False).values.mean(-1)+state['recovery']
    intent,confidence=grasp_weights(model,data)
    denom=(intent*active).sum().clamp_min(1)
    grasp_reduce=lambda value:(value*confidence*active*time).sum()/denom
    directions=F.normalize(tips-data['contact_points'].squeeze(2).detach()[...,None,:],dim=-1)
    opposition=(directions[...,0,None,:]*directions[...,1:,:]).sum(-1)
    return dict(hand_reach_loss=reduce(state['reach'],active)*model.hand_reach_weight,
        hand_normal_loss=reduce(state['orientation'],active)*model.hand_normal_weight,
        hand_collision_loss=reduce(collision+recovery,data['frame_valid'][...,None].expand_as(collision))*model.hand_collision_weight,
        hand_surface_grasp_loss=grasp_reduce(grasp_error)*model.hand_surface_grasp_weight,
        hand_opposition_loss=grasp_reduce(torch.relu(opposition.topk(2,largest=False).values+.2).mean(-1))*model.hand_opposition_weight)
