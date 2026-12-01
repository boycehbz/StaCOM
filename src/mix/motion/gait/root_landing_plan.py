import torch

import torch.nn.functional as F

from mix.motion.gait.trajectory_step_plan import yaw_axes, local_xz

from mix.motion.gait.strict_step_plan import sample

def goals(table, root, rotation, cfg):
    if root is None:
        raise ValueError('Root-relative touchdown requires an explicit world root plan')
    end = (table['root_anchor'] if 'root_anchor' in table else
           sample(root.detach(), table['end']))
    # Fractional rotation interpolation is re-normalized to a yaw-only frame.
    axes = yaw_axes(sample(rotation.detach(), table['end']))
    offset = torch.stack((table['landing'][...,0], torch.zeros_like(table['end']),
                          table['landing'][...,1]), -1)
    return end + (axes @ offset[...,None]).squeeze(-1)

def event_direction(root, table):
    movement = sample(root.detach(),table['end']) - sample(root.detach(),table['start'])
    movement = movement * movement.new_tensor([1.,0.,1.])
    length = movement.norm(dim=-1)
    return movement / length[...,None].clamp_min(1e-6), length

def desired_lead(length, cfg):
    return (.15*length).clamp(cfg.get('root_lead_min_m',.03), cfg.get('root_lead_max_m',.10))

@torch.no_grad()
def canonical_target(model, target, data, native):
    if target.get('_root_relative_landing',False): return target
    from mix.motion.gait.locomotion import world_points
    from utils.rotation_conversions import axis_angle_to_matrix
    from mix.motion.gait.event_book import target_table
    world=world_points(native.detach(),data)
    feet=world[:,:,[60,61,62,63,64,65]].reshape(*world.shape[:2],2,3,3).mean(-2)
    pose=data['pose'];aa=pose[:,:,0,:3] if pose.ndim==4 else pose[:,:,:3]
    rotation=data['motion_frame'][...,:3,:3] @ axis_angle_to_matrix(aa.detach())
    table=target_table(target);root=world[:,:,0]
    end=sample(root,table['end']);axes=yaw_axes(sample(rotation,table['end']))
    sampled=sample(feet,table['end']);bi=torch.arange(len(root),device=root.device)[:,None]
    ki=torch.arange(table['end'].shape[1],device=root.device)[None]
    offset=local_xz(sampled[bi,ki,table['side']]-end,axes)
    # Preserve recorded foot-placement labels; the travel-lead region below is
    # a tolerance, not a replacement demonstration with invented GT landings.
    sign=1-2*table['side'].to(offset)
    offset=torch.stack((sign*(sign*offset[...,0]).clamp_min(.06),offset[...,1]),-1)
    return dict(target,landing=offset.detach(),_root_relative_landing=True)

def quiet_mask(root,valid,fps,cfg):
    """Recent horizontal NET displacement: vertical handling cannot request steps."""
    radius=max(1,round(cfg.get('root_quiet_window_s',.3)*fps))
    ids=torch.arange(root.shape[1],device=root.device)
    left=(ids-radius).clamp_min(0)
    distance=(root.detach()[...,[0,2]]-root.detach()[:,left][...,[0,2]]).norm(dim=-1)
    quiet=(1-distance/cfg.get('root_quiet_distance_m',.02)).clamp(0,1)*valid
    # A sequence cut at t=0 has no history, so it must not count as a standstill.
    quiet[:,:radius]=0
    return quiet

def planted_feet_mask(feet, valid, fps, cfg, ground=0.):
    """Both GT feet remain in place, even if the pelvis shifts while bending."""
    radius=max(1,round(cfg.get('root_quiet_window_s',.3)*fps))
    feet=feet.detach().reshape(*feet.shape[:2],2,3,3)
    ids=torch.arange(feet.shape[1],device=feet.device)
    # Full local excursion rather than net displacement: out-and-back swings
    # and toe pivots must not be mistaken for planted feet. Future GT frames
    # protect takeoff onset; they are training labels, never inference inputs.
    ahead=max(1,round(cfg.get('quiet_foot_lookahead_s',.15)*fps))
    travel=torch.zeros_like(valid); complete=valid.clone()
    for offset in range(-radius,ahead+1):
        index=(ids+offset).clamp(0,feet.shape[1]-1)
        travel=torch.maximum(travel,(feet-feet[:,index]).norm(dim=-1).amax((-1,-2)))
        complete=complete*valid[:,index]
    quiet=(1-travel/cfg.get('quiet_foot_distance_m',.04)).clamp(0,1)*valid
    floor=torch.as_tensor(ground,device=feet.device,dtype=feet.dtype)
    if floor.ndim==1:floor=floor[:,None]
    floor=torch.broadcast_to(floor,valid.shape)
    low=feet[...,1].amin(-1)-floor[...,None]
    grounded=(1-(low.abs()-.02).clamp_min(0)/.03).clamp(0,1).amin(-1)
    quiet=quiet*complete*grounded
    quiet[:,:radius]=0
    return quiet

def stationary_bend_mask(root, feet, valid, fps, cfg, ground=0.):
    """GT-only evidence of a downward bend with both feet remaining planted."""
    radius=max(1,round(cfg.get('bend_quiet_window_s',.2)*fps))
    ids=torch.arange(root.shape[1],device=root.device)
    left=(ids-radius).clamp_min(0)
    right=(ids+radius).clamp_max(root.shape[1]-1)
    drop=root.detach()[:,left,1]-root.detach()[:,right,1]
    descending=((drop-cfg.get('bend_quiet_drop_m',.015))/.03).clamp(0,1)
    foot_cfg=dict(cfg,quiet_foot_distance_m=cfg.get('bend_quiet_foot_distance_m',.06))
    planted=planted_feet_mask(feet,valid,fps,foot_cfg,ground)
    complete=valid[:,left]*valid[:,right]*valid
    return descending*planted*complete

def planner_costs(model,plan,data,world,truth):
    cfg=model.v3_plan_authority_settings;table=plan['book_table'];valid=data['frame_valid'].to(world)
    root=model.last_motion_plan['position'].detach()
    goal=goals(table,root,model.last_motion_plan['rotation'],cfg)
    # Check against the actual generated pelvis too, but stop gradients there.
    end=sample(world.detach()[:,:,0],table['end'])
    direction,length=event_direction(root,table)
    relative=(goal-end)*goal.new_tensor([1.,0.,1.])
    forward=(relative*direction).sum(-1)
    lead=desired_lead(length,cfg)
    lag=F.relu(lead-forward)*(length.detach()>.03)
    far=F.relu(relative.norm(dim=-1)-cfg.get('root_landing_radius_m',.40))
    visible=((table['end']>=0)&(table['end']<=valid.sum(1)[:,None]-1)).to(valid)
    mask=table['active'].detach()*visible
    region=((lag/.10).square()+(far/.10).square())
    region=(region*mask).sum()/mask.sum().clamp_min(1)
    # Penalize new takeoff only, never an ongoing lowering/landing phase. Use
    # immutable GT root demand in training; no object/yaw/height escape route.
    quiet=(planted_feet_mask(truth.detach()[:,:,60:66],valid,model.motion_fps,cfg,
                            data.get('ground_height',model.ground_height))
           if cfg.get('root_quiet_foot_based',False) else
           quiet_mask(truth.detach()[:,:,0],valid,model.motion_fps,cfg))
    times=torch.arange(valid.shape[1],device=world.device,dtype=world.dtype)[None,:,None]
    pulse=torch.exp(-.5*((times-table['start'][:,None])/2.).square())*valid[...,None]
    event_quiet=(pulse*quiet[...,None]).sum(1)/pulse.sum(1).clamp_min(1e-6)
    observable=((table['start']>=0)&(table['start']<=valid.sum(1)[:,None]-1)).to(valid)
    # Soft gate supplies a count gradient even if hard count currently is zero.
    gates=table['gates']*observable
    cost=(event_quiet*gates).sum()/observable.sum().clamp_min(1)
    bend_cost=cost.new_zeros(())
    if cfg.get('bend_quiet_plan_enabled',False):
        bend=stationary_bend_mask(truth.detach()[:,:,0],truth.detach()[:,:,60:66],
                                  valid,model.motion_fps,cfg,
                                  data.get('ground_height',model.ground_height))
        # The soft state keeps a gradient to event count and timing even when
        # the current hard event table contains no takeoff at this frame.
        swing=plan['soft_state'][...,1:].sum((-1,-2))
        bend_cost=(swing*bend).sum()/bend.sum().clamp_min(1)
    return dict(landing_region=region,quiet_takeoff=cost,bend_quiet_takeoff=bend_cost)
