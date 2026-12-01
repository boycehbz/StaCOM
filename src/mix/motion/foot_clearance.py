"""Foot volume and near-future object sweep, within unchanged V53 budgets.

Opt-in geometry, no extra gait events, final filtering, or hand collision.
The resting-object floor is a documented scene estimate, not calibration GT.
"""
import numpy as np
import torch
from torch.nn import functional as F
from mix.motion.feasible import FeasibleGuide
from mix.motion.objectives.raw_constraints import robust, reduce_channels


def resting_floor(mesh, trajectory, old_floor, fps=15.):
    vertices=np.asarray(mesh.vertices)
    world=np.einsum('tij,vj->tvi',trajectory[:,:3,:3],vertices)+trajectory[:,None,:3,3]
    bottom=world[...,1].min(-1)
    speed=np.linalg.norm(np.diff(world,axis=0),axis=-1).max(-1)*fps
    quiet=np.zeros(len(bottom),bool)
    quiet[1:]|=speed<.04;quiet[:-1]|=speed<.04
    boundary=np.arange(len(bottom))<max(8,len(bottom)//4)
    boundary|=np.arange(len(bottom))>=len(bottom)-max(8,len(bottom)//4)
    low=bottom<=np.quantile(bottom,.15)+.02
    chosen=quiet&boundary&low
    record=dict(policy='stationary_low_object_boundary_q10',old_floor_m=float(old_floor),
                candidate_frames=np.flatnonzero(chosen).tolist(),physical_calibration_verified=False)
    if chosen.sum()<6 or np.ptp(bottom)<.08:
        return float(old_floor),dict(record,applied=False,reason='insufficient resting/lift evidence')
    height=float(np.quantile(bottom[chosen],.10))
    if not .02<height-float(old_floor)<.12:
        return float(old_floor),dict(record,applied=False,reason='disagreement outside supported range')
    return height,dict(record,applied=True,floor_m=height,
        object_lowest_first_m=float(bottom[0]),object_lowest_last_m=float(bottom[-1]))


def foot_volumes(markers):
    # Markers: big toe, small toe, heel. A small dorsal offset places sphere
    # centres inside the foot rather than on its lower skin.
    toe=markers[...,:2,:].mean(-2);heel=markers[...,2,:]
    forward=F.normalize(toe-heel,dim=-1,eps=1e-6)
    across=markers[...,1,:]-markers[...,0,:]
    up=F.normalize(torch.cross(forward,across,dim=-1),dim=-1,eps=1e-6)
    up=up*markers.new_tensor([1.,-1.])[None,None,:,None]
    weights=markers.new_tensor([[0.,0.,1.],[.5,0.,.5],[0.,.5,.5],[.65,.35,0.],[.35,.65,0.]])
    return torch.einsum('...mc,sm->...sc',markers,weights)+up[...,None,:]*.035


def foot_depth(state,data,horizon=0):
    centres=state['foot_volume_v54'];b,t=centres.shape[:2]
    # Query foot volumes at current positions against a future object pose.
    indices=(torch.arange(t,device=centres.device)+horizon).clamp_max(t-1)
    pose=data['obj_pose'][:,indices]
    local=torch.einsum('btji,btnj->btni',pose[...,:3,:3],
        centres.flatten(2,3)-pose[...,None,:3,3])
    cloud=data['foot_object_cloud_v54']
    distance=torch.cdist(local.flatten(0,1),cloud[:,None].expand(-1,t,-1,-1).flatten(0,1)).amin(-1)
    distance=distance.reshape(b,t,2,5)
    depth=F.relu(.04-distance-.003).amax(-1)
    if 'foot_box_v54' in state:
        # Reverse object-to-foot volume test closes the gaps between spheres,
        # including the thin leg crossing the instep while no skin sample is
        # inside the narrow chair leg. Box bounds come from neutral foot skin.
        centre,axes,half=state['foot_box_v54']
        obj=torch.einsum('btij,bnj->btni',pose[...,:3,:3],cloud)+pose[...,None,:3,3]
        local_box=torch.einsum('btfji,btfnj->btfni',axes,obj[:,:,None]-centre[:,:,:,None])
        q=local_box.abs()-half[None,None,:,None]
        sdf=q.clamp_min(0).norm(dim=-1)+q.amax(-1).clamp_max(0)
        depth=torch.maximum(depth,F.relu(.004-sdf).amax(-1))
    if horizon:
        # Restrict anticipation to descending geometry and low feet. No
        # obstacle inflation for feet safely lifted above the object path.
        bottom=data['object_bottom_v54']
        descending=(bottom[:,indices]<bottom-.005).to(depth)
        low=(state['sole'].detach()<.12).to(depth)
        valid=data['frame_valid'][:,indices]*data['frame_valid']
        depth=depth*descending[...,None]*low*valid[...,None]
    return depth


def box_axes(markers):
    toe=markers[...,:2,:].mean(-2);heel=markers[...,2,:]
    forward=F.normalize(toe-heel,dim=-1,eps=1e-6)
    across=markers[...,1,:]-markers[...,0,:]
    up=F.normalize(torch.cross(forward,across,dim=-1),dim=-1,eps=1e-6)
    up=up*markers.new_tensor([1.,-1.])[None,None,:,None]
    right=F.normalize(torch.cross(up,forward,dim=-1),dim=-1,eps=1e-6)
    return torch.stack((right,up,forward),-1)


@torch.no_grad()
def calibrated_boxes(model):
    body=model.smpl.model;v=body.v_template;bone=body.lbs_weights.argmax(-1)
    markers=v[body.vertex_joint_selector.extra_joints_idxs[5:11]].reshape(1,1,2,3,3)
    axes=box_axes(markers)[0,0];offset=[];half=[]
    joints=model.smpl.joint_decoder.joint_template
    for foot,(ankle,toe) in enumerate(((7,10),(8,11))):
        skin=v[((bone==ankle)|(bone==toe))&(v[:,1]<joints[ankle,1]+.015)]
        local=(skin-markers[0,0,foot,2])@axes[foot]
        lo=local.amin(0);hi=local.amax(0)
        offset.append((hi+lo)/2);half.append((hi-lo)/2)
    return torch.stack(offset),torch.stack(half)


def foot_boxes(model,markers):
    if not hasattr(model,'_foot_boxes_v54'):
        model._foot_boxes_v54=calibrated_boxes(model)
    offset,half=model._foot_boxes_v54;axes=box_axes(markers)
    centres=markers[...,2,:]+torch.einsum('btfij,fj->btfi',axes,offset)
    return centres,axes,half


class FootGuide(FeasibleGuide):
    def reset(self):
        super().reset()
        self.foot_target_records=[]

    @torch.no_grad()
    def prepare_foot_targets(self,state,data):
        """Choose one clear landing per existing stance, inside the old 24cm cap.

        Check the whole stance interval, not just touchdown. Ground the proxy
        for planning, so initial floating/sunken feet cannot hide obstruction.
        """
        from scipy.spatial import cKDTree
        from mix.motion.support_guidance import segments
        centres=state['foot_volume_v54'].detach().cpu().numpy()
        ankles=state['world'][:,:,[7,8]][...,[0,2]].cpu().numpy()
        sole=state['sole'].cpu().numpy();target=self.target.cpu().numpy().copy()
        base=self.recovery_base_target_v53.cpu().numpy()
        pose=data['obj_pose'].cpu().numpy();valid=data['frame_valid'].cpu().numpy()
        angles=np.arange(16)*2*np.pi/16
        direction=np.stack((np.cos(angles),np.sin(angles)),-1)
        offsets=np.concatenate((np.zeros((1,2)),(direction[:,None]*np.array([.02,.04,.06,.08,.12])[None,:,None]).reshape(-1,2)))
        records=[]
        for actor in range(len(target)):
            tree=cKDTree(data['foot_object_cloud_v54'][actor].cpu().numpy())
            for foot in (0,1):
                for start,end in segments((self.stance[actor].cpu().numpy()[:,foot])&(valid[actor]>.5)):
                    anchor=np.median(target[actor,start:end,foot],axis=0)
                    choices=anchor+offsets
                    original=np.median(base[actor,start:end,foot],axis=0)
                    allowed=np.linalg.norm(choices-original,axis=-1)<=.240001
                    points=centres[actor,start:end,foot].copy()
                    points[...,1]+=(.002-sole[actor,start:end,foot])[:,None]
                    proposal=np.broadcast_to(points[:,None],(end-start,len(choices),5,3)).copy()
                    proposal[...,[0,2]]+=choices[None,:,None]-ankles[actor,start:end,foot][:,None,None]
                    local=np.einsum('tji,tnsj->tnsi',pose[actor,start:end,:3,:3],proposal-pose[actor,start:end,None,None,:3,3])
                    distance=tree.query(local.reshape(-1,3))[0].reshape(local.shape[:-1])
                    depth=np.maximum(.04-distance-.003,0).max((0,2))
                    if 'foot_box_v54' in state:
                        bc,ba,bh=[v.detach().cpu().numpy() for v in state['foot_box_v54']]
                        cloud=data['foot_object_cloud_v54'][actor].cpu().numpy()
                        for frame_index in range(start,end):
                            obj=cloud@pose[actor,frame_index,:3,:3].T+pose[actor,frame_index,:3,3]
                            centre=bc[actor,frame_index,foot].copy()
                            centre[1]+=.002-sole[actor,frame_index,foot]
                            boxes=np.broadcast_to(centre,(len(choices),3)).copy()
                            boxes[:,[0,2]]+=choices-ankles[actor,frame_index,foot]
                            coords=(obj[None]-boxes[:,None])@ba[actor,frame_index,foot]
                            q=np.abs(coords)-bh[foot]
                            sdf=np.linalg.norm(np.maximum(q,0),axis=-1)+np.minimum(q.max(-1),0)
                            depth=np.maximum(depth,np.maximum(.004-sdf,0).max(-1))
                    cost=20*(depth/.015)**2+.3*(np.linalg.norm(offsets,axis=-1)/.04)**2
                    cost[~allowed]=np.inf
                    if not allowed.any():continue
                    chosen=int(cost.argmin())
                    if chosen and depth[chosen]<depth[0]-.002:
                        target[actor,start:end,foot]=choices[chosen]
                        records.append(dict(actor=actor,foot=foot,start=start,end=end,
                            shift_m=float(np.linalg.norm(offsets[chosen])),old_depth_m=float(depth[0]),new_depth_m=float(depth[chosen])))
                for start,end in segments(~self.stance[actor,:,foot].cpu().numpy()):
                    if start==0 or end>=len(target[actor]):continue
                    u=np.linspace(0,1,end-start+2);blend=10*u**3-15*u**4+6*u**5
                    left,right=target[actor,start-1,foot].copy(),target[actor,end,foot].copy()
                    target[actor,start-1:end+1,foot]=left+blend[:,None]*(right-left)
        self.target=torch.as_tensor(target,device=self.target.device,dtype=self.target.dtype)
        self.foot_target_records=records

    def loss(self,state,valid,original,stance):
        cost=super().loss(state,valid,original,stance)
        if 'foot_volume_v54' in state:
            depth=foot_depth(state,self.data)
            cost+=24*reduce_channels(robust(depth/.015),valid)
            future=torch.maximum(foot_depth(state,self.data,3),foot_depth(state,self.data,6))
            cost+=6*reduce_channels(robust(future/.015),valid)
        return cost

    def metadata(self):
        result=super().metadata()
        result.update(foot_clearance_v54=True,foot_volume_radius_m=.04,
                      foot_box='neutral SMPL-X complete foot skin bounds below ankle+1.5cm; reverse object queries',
                      foot_surface_cloud_points=4096,future_object_horizons_frames=[3,6],
                      displacement_limits_changed=False,new_events_added=0,
                      foot_anchor_avoidance=getattr(self,'foot_target_records',[]))
        return result
