import torch

from torch.nn import functional as F

from mix.motion.idle_stability import IdleStabilityGuide

from mix.motion.stability import smooth

from utils.foot_geometry import raw_rotations

from mix.motion.objectives.raw_constraints import reduce_channels, robust

VERSION='support_relative_body_pose_v51'

SETTINGS=dict(support_margin_m=.045, shin_back_ratio=.16, shin_side_ratio=.35,
              sole_height_range_m=.035, body_weight=36., shin_weight=18.,
              sole_weight=8.,
              whole_back_weight=60., whole_back_allowance_m=.05)

def axes(rotation):
    right=rotation[..., :,0].detach().clone();right[...,1]=0
    right=F.normalize(right,dim=-1,eps=1e-6)
    up=torch.zeros_like(right);up[...,1]=1
    return right,torch.cross(right,up,dim=-1)

def support_weights(stance,valid):
    # Soft onset/off only at real phase changes. Sequence endpoints stay
    # constrained, unlike the old idle gate that is zero at both ends.
    s=stance.to(valid)*valid[...,None]
    return s*smooth(s,width=5,valid=valid)

def features(state,right,forward,stance):
    world=state['world'];markers=state['foot_markers']
    root=world[:,:,0];neck=world[:,:,12]
    relative=markers-root[:,:,None,None]
    coords=torch.stack(((relative*right[:,:,None,None]).sum(-1),
                        (relative*forward[:,:,None,None]).sum(-1)),-1)
    supported=stance.bool()[...,None,None]
    lo=torch.where(supported,coords,torch.full_like(coords,1e3)).amin((-3,-2))
    hi=torch.where(supported,coords,torch.full_like(coords,-1e3)).amax((-3,-2))
    # A trunk representative point allows normal forward bending and a
    # pelvis behind the feet when chest mass is carried forward.
    trunk=.4*(neck-root)
    proxy=torch.stack(((trunk*right).sum(-1),(trunk*forward).sum(-1)),-1)
    shins=world[:,:,[4,5]]-world[:,:,[7,8]]
    back=-(shins*forward[:,:,None]).sum(-1)
    side=(shins*right[:,:,None]).sum(-1).abs()
    height=shins[...,1].clamp_min(.10)
    sole_range=markers[...,1].amax(-1)-markers[...,1].amin(-1)
    centres=markers.mean(-2)
    weights=stance.to(world)[...,None]
    base=(centres*weights).sum(-2)/weights.sum(-2).clamp_min(1)
    whole_back=-((neck-base)*forward).sum(-1)
    return dict(lo=lo,hi=hi,proxy=proxy,shin_back=back,shin_side=side,
        shin_height=height,sole_range=sole_range,relative_feet=centres-root[:,:,None],whole_back=whole_back)

def penalties(f,stance,valid,weights,settings=SETTINGS):
    # Global placement cues apply during sustained double support. A moving
    # body's position relative to one planted foot is not a static-balance
    # target. Requiring matching neighbouring phases avoids a discontinuous
    # support envelope attracting the legs at takeoff and touchdown.
    double=stance.all(-1).to(valid)
    stable=double*valid
    left=torch.cat((stable[:,:1],stable[:,:-1]),1)
    right=torch.cat((stable[:,1:],stable[:,-1:]),1)
    stable=stable*left*right
    support=stable*smooth(stable[...,None],width=5,valid=valid)[...,0]
    margin=torch.full_like(double,settings['support_margin_m'])
    outside=F.relu(f['lo']-f['proxy']-margin[...,None])+F.relu(f['proxy']-f['hi']-margin[...,None])
    body=settings['body_weight']*reduce_channels(robust(outside/.04),support)
    backward=F.relu(f['shin_back']-settings['shin_back_ratio']*f['shin_height'])
    lateral=F.relu(f['shin_side']-settings['shin_side_ratio']*f['shin_height'])
    shin=settings['shin_weight']*reduce_channels(robust(backward/.04)+robust(lateral/.05),weights)
    flat=settings['sole_weight']*reduce_channels(robust(F.relu(f['sole_range']-settings['sole_height_range_m'])/.02),weights)
    # The neck-to-support cue detects the visible whole-body backward lean
    # even when local spine angles look acceptable. No upright target is
    # imposed during single-support travel or on legitimate forward bends.
    rear_allow=settings['whole_back_allowance_m']
    rear=settings['whole_back_weight']*reduce_channels(robust(F.relu(f['whole_back']-rear_allow)/.04),support)
    return body+shin+flat+rear

class SupportPoseGuide(IdleStabilityGuide):
    @torch.no_grad()
    def initialize(self,model,reference,data):
        if self.initialized:return
        super().initialize(model,reference,data)
        from mix.motion.contact_support import geometry
        state=geometry(model,reference,data)
        self.pose_axes=axes(data['motion_frame'][...,:3,:3]@raw_rotations(reference)[:,:,0])
        self.pose_weights=support_weights(self.stance,self.stability_valid)

    def stability_loss(self,model,candidate,state,valid):
        base=super().stability_loss(model,candidate,state,valid)
        f=features(state,*self.pose_axes,self.stance)
        penalty=penalties(f,self.stance,valid,self.pose_weights)
        return base+penalty

    def metadata(self):
        result=super().metadata()
        result.update(support_pose_version=VERSION,support_pose_settings=SETTINGS,
            support_pose_reference='generated_first_guided_endpoint',
            balance_proxy='0.6 pelvis + 0.4 neck; posture cue, not physical COM',
            body_balance_gate='double support, eroded one frame at phase changes, smooth weights',
            foot_heading_acceleration_constraint=False)
        return result
