import math

import torch

from torch import nn

import torch.nn.functional as F

from utils.hand_geometry import SparseHandDecoder, motion_frame, transform_points

from utils.distance import query_distance

from mix.motion.gait.locomotion import world_points

class SparseTorsoDecoder(nn.Module):
    forward=SparseHandDecoder.forward

    def __init__(self, body):
        super().__init__()
        # Spatially cover pelvis, lower/mid spine and chest; exclude arms,
        # hands, head and legs by dominant skinning influence.
        dominant=body.lbs_weights.argmax(-1)
        selected=[]
        for joint in (0,3,6,9):
            ids=(dominant==joint).nonzero().flatten()
            points=body.v_template[ids]
            distance=torch.full((len(ids),),float('inf'),device=ids.device)
            index=0
            for _ in range(min(24,len(ids))):
                selected.append(ids[index])
                distance=torch.minimum(distance,(points-points[index]).square().sum(-1))
                index=int(distance.argmax())
        ids=torch.stack(selected)
        for name,value in dict(ids=ids,template=body.v_template[ids],
            dirs=torch.cat((body.shapedirs,body.expr_dirs),-1)[ids],
            pose_dirs=body.posedirs.reshape(body.posedirs.shape[0],-1,3)[:,ids].flatten(1),
            weights=body.lbs_weights[ids]).items():
            self.register_buffer(name,value.detach().clone(),persistent=False)

def init_spacing(model, config):
    model.spacing_enabled=bool(getattr(config,'spacing_enabled',False))
    defaults=dict(plan_torso_spacing_weight=10.,plan_arm_workspace_weight=15.,
                  spacing_torso_margin_m=.02,spacing_arm_margin_ratio=.10,
                  spacing_gt_penetration_tolerance_m=.003,spacing_gt_hand_error_m=.06)
    for name,value in defaults.items():
        value=float(getattr(config,name,value))
        if not math.isfinite(value) or value<0:raise ValueError(name)
        setattr(model,name,value)
    if model.spacing_enabled:
        if not model.hand_fit_enabled:raise ValueError('Spacing requires the root/spine-isolated hand fitting mode')
        if any(getattr(model,k+'_weight')!=0 for k in ('plan_root_consistency','plan_reach','plan_contact_frame')):
            raise ValueError('Spacing replaces reach/contact-frame planning; disable those and plan_root_consistency')
        model.sparse_torso=SparseTorsoDecoder(model.smpl.model)
        model.posture_loss_names+=('plan_torso_spacing','plan_arm_workspace')

def outside_band(value, lower, upper):
    return F.relu(lower-value).square()+F.relu(value-upper).square()

@torch.no_grad()
def prepare_targets(model, gt, native, data):
    if '_spacing_targets' in data:return data['_spacing_targets']
    from mix.motion.gait.spacing_cache import read_targets,save_targets
    cached=read_targets(data)
    if cached is not None:
        data['_spacing_targets']=cached
        return cached
    torso,_=model.sparse_torso(model.smpl,gt.detach())
    signed,known=query_distance(torso,data)
    clearance=signed.amin(-1)
    frame=data['frame_valid']>.5
    torso_valid=frame&known.all(-1)&(clearance>=-model.spacing_gt_penetration_tolerance_m)
    truth=world_points(native.detach(),data)
    target=world_points(data['contact_points'].squeeze(2).detach(),data)
    shoulder=truth[:,:,[16,17]]
    elbow=truth[:,:,[18,19]];wrist=truth[:,:,[20,21]]
    upper=(shoulder-elbow).norm(dim=-1);lower=(wrist-elbow).norm(dim=-1)
    # Reach includes a palm offset, while the lower bound comes from this
    # actual GT interaction. Bent-elbow carrying is not inherently invalid.
    length=upper+lower+.08
    distance=(target-shoulder).norm(dim=-1)
    elbow_cos=(F.normalize(shoulder-elbow,dim=-1)*F.normalize(wrist-elbow,dim=-1)).sum(-1)
    hand_error=data.get('gt_palm_surface_error_m')
    if hand_error is None:
        hv,_=model.sparse_hands(model.smpl,gt.detach())
        contact=data['contact_points'].squeeze(2)
        hand_error=torch.stack([(hv[:,:,getattr(model.sparse_hands,'palm_'+str(h))]-contact[:,:,h,None]).norm(dim=-1).amin(-1) for h in range(2)],-1)
    arm_valid=(data['contact_valid'].squeeze(2)>.5)&torso_valid[...,None]
    arm_valid&=(hand_error<=model.spacing_gt_hand_error_m)&(distance<=length)&(upper>.05)&(lower>.05)
    arm_valid&=elbow_cos<math.cos(math.radians(20.))
    margin=model.spacing_arm_margin_ratio*length
    targets=dict(torso=torso,root=truth[:,:,0],shoulder=shoulder,target=target,
        torso_lower=(clearance-model.spacing_torso_margin_m).clamp_min(0),
        torso_upper=clearance.clamp_min(0)+model.spacing_torso_margin_m,torso_valid=torso_valid,
        arm_lower=(distance-margin).clamp_min(0),arm_upper=torch.minimum(distance+margin,length),
        arm_valid=arm_valid,gt_clearance=clearance,gt_shoulder_distance=distance)
    data['_spacing_targets']=targets
    save_targets(targets,data)
    return targets

def plan_values(model, position, data, targets):
    # Translate recorded torso/shoulders with the predicted pelvis. Its
    # recorded heading is fixed; rotating the planner cannot evade this loss.
    shift=position-targets['root']
    world_torso=world_points(targets['torso'],data)+shift[...,None,:]
    torso=transform_points(world_torso,torch.eye(4,device=position.device,dtype=position.dtype).expand_as(data['obj_pose']),motion_frame(data))
    signed,known=query_distance(torso,data)
    # Unknown signs are treated pessimistically, never rewarded as clearance.
    conservative=torch.where(known,signed,-signed.abs())
    clearance=conservative.amin(-1)
    distance=(targets['target']-(targets['shoulder']+shift[...,None,:])).norm(dim=-1)
    return dict(torso_error=outside_band(clearance,targets['torso_lower'],targets['torso_upper']),
        arm_error=outside_band(distance,targets['arm_lower'],targets['arm_upper']),
        clearance=clearance,shoulder_distance=distance,known=known.all(-1))

def planner_spacing_losses(model,data,gt,native):
    if not getattr(model,'spacing_enabled',False):return {}
    target=prepare_targets(model,gt,native,data)
    values=plan_values(model,model.last_motion_plan['position'],data,target)
    reduce=lambda x,m:(x*m).sum()/m.sum().clamp_min(1)
    return dict(plan_torso_spacing_loss=reduce(values['torso_error'],target['torso_valid'])*model.plan_torso_spacing_weight,
                plan_arm_workspace_loss=reduce(values['arm_error'],target['arm_valid'])*model.plan_arm_workspace_weight)
