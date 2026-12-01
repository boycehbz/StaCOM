import math

import torch

from torch.nn import functional as F

from mix.motion.objectives.raw_constraints import robust, reduce_channels, contact_targets

from utils.foot_geometry import raw_rotations

from mix.motion.gait.locomotion import world_points

from mix.motion.support_guidance import SupportGuide,segments

VERSION='mix_torso_leg_stability_v4_1_spine_only'

EXTRA=('v4_leg_collision_loss','v4_foot_separation_loss',
       'v4_torso_envelope_loss','v4_torso_coordination_loss','v4_torso_sway_loss',
       'v41_root_tilt_continuity_loss')

TORSO_JOINTS=(3,6,9)

def smooth(value,width=7,valid=None):
    if value.shape[1]<2:return value
    if valid is not None:
        weight=valid.reshape(*valid.shape,*([1]*(value.ndim-2)))
        numerator=smooth(value*weight,width)
        denominator=smooth(weight.expand_as(value),width).clamp_min(1e-6)
        return numerator/denominator
    flat=value.flatten(2).transpose(1,2)
    result=F.avg_pool1d(F.pad(flat,(width//2,width//2),mode='replicate'),width,1)
    return result.transpose(1,2).reshape_as(value)

def lateral_axis(world):
    axis=(world[:,:,2]-world[:,:,1])[...,[0,2]]
    return F.normalize(axis,dim=-1,eps=1e-6)

def lower_leg_depth(world):
    # Opposing shins, feet, thigh/shin and shin/foot. Same-leg adjacent
    # segments and all hand/arm pairs are deliberately excluded.
    bones=((4,7,.04),(5,8,.04),(7,10,.035),(8,11,.035),
           (1,4,.05),(2,5,.05))
    pairs=((0,1),(2,3),(0,3),(1,2),(4,1),(5,0))
    u=torch.linspace(0,1,7,device=world.device,dtype=world.dtype)[None,None,:,None]
    points=[world[:,:,a,None]*(1-u)+world[:,:,b,None]*u for a,b,_ in bones]
    return torch.stack([F.relu(bones[a][2]+bones[b][2]-
        torch.cdist(points[a],points[b]).amin((-1,-2))) for a,b in pairs],-1)

def leg_losses(world,sole,valid,stance):
    depth=lower_leg_depth(world)
    ankle=world[:,:,[7,8]][...,[0,2]]
    signed=((ankle[:,:,1]-ankle[:,:,0])*lateral_axis(world)).sum(-1)
    # Never force a fixed width in an airborne crossing. Low feet or genuine
    # double support need a modest lateral gap, including touchdown.
    low=(sole.detach().amax(-1)<.035).to(valid)
    double=(stance.detach().amin(-1)>.5).to(valid)
    mask=valid*torch.maximum(low,double)
    return (2*reduce_channels(robust(depth/.025),valid),
            3*reduce_channels(robust(F.relu(.09-signed)/.04),mask))

def torso_features(world,root_rotation):
    # Root forward can become almost vertical during a bow. Projecting that
    # vector gives an ill-conditioned heading and a spurious 180deg flip.
    # The anatomical lateral axis stays horizontal in a sagittal bow.
    right=root_rotation[..., :,0].detach().clone()
    right[...,1]=0
    right=F.normalize(right,dim=-1,eps=1e-6)
    up_axis=torch.zeros_like(right);up_axis[...,1]=1
    heading=torch.cross(right,up_axis,dim=-1)
    axes=torch.stack((right,up_axis,heading),-1)
    torso=F.normalize(world[:,:,12]-world[:,:,0],dim=-1,eps=1e-6)
    forward=(torso*axes[..., :,2]).sum(-1)
    side=(torso*axes[..., :,0]).sum(-1)
    pitch=torch.atan2(forward,torso[...,1])
    roll=torch.atan2(side,torch.sqrt(torso[...,1].square()+forward.square()+1e-8))
    up=root_rotation[..., :,1]
    pelvis=torch.atan2((up*axes[..., :,2]).sum(-1),up[...,1])
    return torch.stack((pitch,roll,pelvis),-1)

@torch.no_grad()
def task_limits(data,valid):
    condition=contact_targets(data)
    active=condition['contact_valid'].reshape(*valid.shape,2)*valid[...,None]
    points=condition['contact_points'].reshape(*valid.shape,2,3)
    points=world_points(points,data)
    floor=torch.as_tensor(data.get('ground_height',0.),device=valid.device,dtype=valid.dtype)
    if floor.ndim==1:floor=floor[:,None]
    height=points[...,1]-floor[...,None]
    # Low pickup permits a deep bow. Nearby free frames also get a smooth
    # allowance, avoiding abrupt upright targets at touch/release boundaries.
    low=(((.95-height)/.50).clamp(0,1)*active).amax(-1)
    envelope=F.max_pool1d(F.pad(low[:,None],(7,7),mode='replicate'),15,1)[:,0]
    low=smooth(envelope[...,None],9)[...,0]
    forward=(18+92*low)*math.pi/180
    backward=torch.full_like(forward,8*math.pi/180)
    side=(9+6*low)*math.pi/180
    return forward,backward,side

def torso_losses(features,valid,limits,reference):
    forward,backward,side=limits
    pitch,roll,pelvis=features.unbind(-1)
    excess=F.relu(pitch-forward)+F.relu(-pitch-backward)
    envelope=2*reduce_channels(robust(excess/math.radians(10))+
        robust(F.relu(roll.abs()-side)/math.radians(8)),valid)
    # Global pelvis and spinal bend must cooperate, rather than tipping the
    # entire rigid body to achieve a legitimate forward pickup.
    target=(reference[...,0]-reference[...,2]).detach()
    coordination=reduce_channels(robust(F.relu(
        ((pitch-pelvis)-target).abs()-math.radians(8))/math.radians(10)),valid)
    terms=[]
    for lag in (1,3,6):
        if features.shape[1]<=2*lag:continue
        delta=features[:,2*lag:]-2*features[:,lag:-lag]+features[:,:-2*lag]
        teacher=reference[:,2*lag:]-2*reference[:,lag:-lag]+reference[:,:-2*lag]
        mask=valid[:,2*lag:]*valid[:,lag:-lag]*valid[:,:-2*lag]
        allowance=teacher.detach().abs()+math.radians(.6*lag)
        terms.append(reduce_channels(robust(F.relu(delta.abs()-allowance)/math.radians(1.5*lag)),mask))
    sway=2*torch.stack(terms).mean() if terms else features.sum()*0
    # Penalize sudden changes in torso pitch/roll itself. The previous
    # version only compared second differences against a teacher allowance;
    # root corrections could still amplify a one-frame rotation.
    if features.shape[1] > 1:
        velocity=torch.diff(features[...,:2],dim=1)
        teacher_velocity=torch.diff(reference[...,:2],dim=1)
        vm=valid[:,1:]*valid[:,:-1]
        continuity=reduce_channels(robust((velocity-teacher_velocity.detach())/math.radians(2.5)),vm)
        sway=sway+1.5*continuity
    return envelope,coordination,sway

def training_losses(model,motion,state,data):
    valid=data['frame_valid'];stance=data['v2_teacher_stance']
    collision,separation=leg_losses(state['world'],state['sole'],valid,stance)
    frame=data['motion_frame'][...,:3,:3]
    rotation=raw_rotations(motion)
    features=torso_features(state['world'],frame@rotation[:,:,0])
    with torch.no_grad():
        truth=world_points(data['native_joints'],data)
        gtrot=raw_rotations(model._encode_motion(data))
        reference=smooth(torso_features(truth,frame@gtrot[:,:,0]),valid=valid)
    envelope,coordination,sway=torso_losses(features,valid,task_limits(data,valid),reference)
    direction=F.normalize(state['world'][:,:,12]-state['world'][:,:,0],dim=-1,eps=1e-6)
    teacher_direction=smooth(F.normalize(truth[:,:,12]-truth[:,:,0],dim=-1,eps=1e-6),width=9,valid=valid)
    triple=valid[:,2:]*valid[:,1:-1]*valid[:,:-2]
    residual=torch.diff(direction-teacher_direction,n=2,dim=1)
    sway=sway+4*reduce_channels(robust(residual/.015),triple)
    root_up=(frame@rotation[:,:,0])[...,:,1]
    gt_up=smooth((frame@gtrot[:,:,0])[...,:,1],width=9,valid=valid)
    root_residual=root_up-gt_up
    root_fine=3*reduce_channels(robust(torch.diff(root_residual,n=2,dim=1)/.01),triple)
    pair=valid[:,1:]*valid[:,:-1]
    root_fine=root_fine+reduce_channels(robust(torch.diff(root_residual,dim=1)/.025),pair)
    return dict(zip(EXTRA,(collision,separation,envelope,coordination,sway,root_fine)))

class StabilityGuide(SupportGuide):
    """Check joint targets before optimization, preserving the network clock."""
    torso_joints=TORSO_JOINTS

    def smooth_torso_correction(self,angles,valid,joints):
        result=angles.clone()
        ids=[joints.index(j) for j in self.torso_joints]
        result[:,:,ids]=smooth(angles[:,:,ids],width=9,valid=valid)*valid[...,None,None]
        return result
    @torch.no_grad()
    def initialize(self,model,reference,data):
        if self.initialized:return
        super().initialize(model,reference,data)
        from mix.motion.contact_support import geometry
        state=geometry(model,reference,data)
        valid=data['frame_valid'].clone()
        if model.mix_actor is not None:valid[1-model.mix_actor]=0
        self.stability_valid=valid
        axis=lateral_axis(state['world'])
        original=self.target.clone()
        # Constant correction per stance; no per-frame anchor jitter. Joint
        # passes couple each foot with the other side's overlapping support.
        if not getattr(self, 'shared_plan_v50', False):
            for _ in range(4):
                for b in range(len(valid)):
                    for h in (0,1):
                        for start,end in segments((self.stance[b,:,h]&self.constraint_mask[b,:,h]).cpu().numpy()):
                            both=self.stance[b,start:end,1-h]&self.constraint_mask[b,start:end,1-h]
                            if not both.any():continue
                            direction=F.normalize(axis[b,start:end].mean(0),dim=-1,eps=1e-6)
                            gap=((self.target[b,start:end,1]-self.target[b,start:end,0])*direction).sum(-1)
                            shift=.5*F.relu(.10-gap[both]).max()
                            sign=-1 if h==0 else 1
                            used=((self.target[b,start:end,h]-original[b,start:end,h])*direction).sum(-1).abs().max()
                            shift=shift.clamp_max((.08-used).clamp_min(0))
                            self.target[b,start:end,h]+=sign*shift*direction
            # Reconstruct the SAME existing swings from the adjusted anchors.
            for event in self.events:
                b,h,s,e=(event[k] for k in ('actor','foot','start','end'))
                left=s-1;right=e
                u=torch.linspace(0,1,right-left+1,device=reference.device,dtype=reference.dtype)
                blend=10*u**3-15*u**4+6*u**5
                a,z=self.target[b,left,h].clone(),self.target[b,right,h].clone()
                self.target[b,left:right+1,h]=a[None]+blend[:,None]*(z-a)[None]
                direction=axis[b,left:right+1]
                other=self.target[b,left:right+1,1-h]
                own=self.target[b,left:right+1,h]
                signed=((own-other)*direction).sum(-1)*(1 if h==1 else -1)
                # Small outward bow avoids the planted leg without inventing a
                # new takeoff or changing either landing endpoint.
                offset=F.relu(.08-signed).clamp_max(.08)*torch.sin(math.pi*u).square()
                self.target[b,left:right+1,h]+=offset[:,None]*direction*(1 if h==1 else -1)
        self.target_adjustment_max_m=float((self.target-original).norm(dim=-1).max())
        frame=data['motion_frame'][...,:3,:3]
        rotations=raw_rotations(reference)
        self.stability_limits=task_limits(data,valid)
        features=torso_features(state['world'],frame@rotations[:,:,0])
        target=smooth(features,valid=valid)
        forward,backward,side=self.stability_limits
        target[...,0]=torch.minimum(torch.maximum(target[...,0],-backward),forward)
        target[...,1]=torch.minimum(torch.maximum(target[...,1],-side),side)
        self.stability_direction_teacher=smooth(F.normalize(state['world'][:,:,12]-state['world'][:,:,0],dim=-1,eps=1e-6),width=9,valid=valid)
        self.stability_teacher=target
        self.stability_rotations=rotations.detach().clone()

    @torch.no_grad()
    def bound_torso(self,reference,angles,joints):
        # One cumulative budget over all guided nodes; bound optimizer
        # variables rather than projecting the delivered motion afterwards.
        from utils.rotation_conversions import axis_angle_to_matrix,matrix_to_axis_angle
        current=raw_rotations(reference)[:,:,:10]
        ids=list(TORSO_JOINTS)
        offsets=[joints.index(j) for j in ids]
        base=self.stability_rotations[:,:,ids]
        proposed=current[:,:,ids]@axis_angle_to_matrix(angles[:,:,offsets])
        cumulative=matrix_to_axis_angle(base.transpose(-1,-2)@proposed)
        limits=angles.new_tensor([7,7,7])[None,None,:,None]*math.pi/180
        bounded=cumulative*(limits/cumulative.norm(dim=-1,keepdim=True).clamp_min(1e-8)).clamp_max(1)
        correction=current[:,:,ids].transpose(-1,-2)@base@axis_angle_to_matrix(bounded)
        angles[:,:,offsets]=matrix_to_axis_angle(correction)*self.stability_valid[...,None,None]

    def stability_loss(self,model,candidate,state,valid):
        frame=self.data['motion_frame'][...,:3,:3]
        features=torso_features(state['world'],frame@raw_rotations(candidate)[:,:,0])
        values=torso_losses(features,valid,self.stability_limits,self.stability_teacher)
        legs=leg_losses(state['world'],state['sole'],valid,self.stance.to(valid))
        # Local targets only; guide updates torso articulation, not GT motion.
        tracking=reduce_channels(robust((features-self.stability_teacher)/math.radians(10)),valid)
        # Signed residual continuity also penalizes sub-threshold wobble.
        # Compare against a low-frequency direction, avoiding Euler wraps.
        torso=F.normalize(state['world'][:,:,12]-state['world'][:,:,0],dim=-1,eps=1e-6)
        delta=torch.diff(torso-self.stability_direction_teacher,n=2,dim=1)
        triple=valid[:,2:]*valid[:,1:-1]*valid[:,:-2]
        fine=reduce_channels(robust(delta/.012),triple)
        return 6*sum(values)+5*sum(legs)+2*tracking+18*fine

    def metadata(self):
        result=super().metadata()
        result.update(stability_version=VERSION,torso_guidance=True,torso_joints=list(self.torso_joints),root_rotation_guidance=False,lower_leg_collision=True,
            target_adjustment_max_m=getattr(self,'target_adjustment_max_m',0.),
            new_events_added=0,stance_anchor_shift_limit_m=.08)
        return result
