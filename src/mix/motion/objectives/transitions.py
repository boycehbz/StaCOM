import torch

from torch import nn

from utils.rotation_conversions import matrix_to_axis_angle, rotation_6d_to_matrix

def contact_context(data, window=15):
    points = data['contact_points'].squeeze(2)
    normals = data.get('contact_normals', torch.zeros_like(data['contact_points'])).squeeze(2)
    frame = data.get('frame_valid', torch.ones_like(points[...,0,0])) > .5
    active = (data['contact_valid'].squeeze(2) > .5) & frame[...,None]
    B,T,H = active.shape
    index = torch.arange(T,device=points.device)[None,:,None].expand(B,T,H)
    previous = torch.where(active,index,-1).cummax(1).values
    following = torch.where(active,index,T).flip(1).cummin(1).values.flip(1)
    known = ((previous >= 0) | (following < T)) & frame[...,None]
    selected = torch.where(previous >= 0,previous,following).clamp(0,T-1)
    gather = selected[...,None].expand(-1,-1,-1,3)
    anchor = torch.where(known[...,None],points.gather(1,gather),0.)
    normal = torch.where(known[...,None],normals.gather(1,gather),0.)
    if 'motion_frame' in data:
        from utils.hand_geometry import transform_points
        local=transform_points(points,data['motion_frame'],data['obj_pose'])
        retained=local.gather(1,gather)
        anchor=torch.where(known[...,None],transform_points(retained,data['obj_pose'],data['motion_frame']),0.)
        rotation=data['obj_pose'][...,:3,:3]
        local_normal=torch.einsum('btji,bthj->bthi',rotation,normals)
        normal=torch.where(known[...,None],torch.einsum('btij,bthj->bthi',rotation,local_normal.gather(1,gather)),0.)
    since = torch.where(previous >= 0,index-previous,window)
    until = torch.where(following < T,following-index,window)
    approach = (~active) & (following < T) & (until <= window) & frame[...,None]
    release = (~active) & (previous >= 0) & (since <= window) & frame[...,None]
    features = torch.cat([anchor,normal,known[...,None],active[...,None],approach[...,None],
                          release[...,None],since.clamp(0,window)[...,None]/window,
                          until.clamp(0,window)[...,None]/window],dim=-1)
    features = features * frame[...,None,None]
    return features.flatten(-2), active, release, previous

def release_window(data, before=5, after=15):
    """Per-hand windows around observed 1->0 edges, never padding edges."""
    valid = data['contact_valid'].squeeze(2) > .5
    frame = data.get('frame_valid',torch.ones_like(valid[...,0])) > .5
    event = torch.zeros_like(valid)
    event[:,1:] = valid[:,:-1] & ~valid[:,1:] & (frame[:,:-1]&frame[:,1:])[...,None]
    result = torch.zeros_like(valid)
    T = valid.shape[1]
    for offset in range(-before,after+1):
        if abs(offset) >= T:
            continue
        if offset < 0:
            result[:,:T+offset] |= event[:,-offset:]
        elif offset > 0:
            result[:,offset:] |= event[:,:T-offset]
        else:
            result |= event
    return result & frame[...,None]

class MotionTransitions:
    transition_names = ('initial_position','initial_rotation','initial_prediction_position',
                        'initial_prediction_rotation','initial_prediction_geometry',
                        'release_hand_position','release_hand_velocity','release_body_rotation',
                        'release_root_position','release_root_velocity')

    def init_transitions(self, config):
        self.transitions_enabled = bool(getattr(config,'transitions_enabled',False))
        if not self.transitions_enabled:
            return
        self.transition_phase_frames = int(getattr(config,'transition_phase_frames',15))
        self.release_before_frames = int(getattr(config,'release_before_frames',5))
        self.release_after_frames = int(getattr(config,'release_after_frames',15))
        self.initial_supervision_frames = int(getattr(config,'initial_supervision_frames',8))
        if min(self.transition_phase_frames,self.initial_supervision_frames) < 1 or min(self.release_before_frames,self.release_after_frames) < 0:
            raise ValueError('Invalid contact phase / initial supervision window')
        defaults = (2.,6.,10.,10.,1.,2.,6.,2.,1.,2.)
        for name,weight in zip(self.transition_names,defaults):
            weight = float(getattr(config,name+'_weight',weight))
            if weight < 0:
                raise ValueError('Transition weights must be nonnegative')
            setattr(self,name+'_weight',weight)
        self.contact_context_project = nn.Sequential(nn.Linear(24,256),nn.SiLU(),nn.Linear(256,self.latent_dim))
        self.initial_root_enabled = not bool(getattr(config,'round6_enabled',False))
        self.last_initial_prediction = None
        if not self.initial_root_enabled:
            self.transition_names = tuple(n for n in self.transition_names if not n.startswith('initial_prediction'))
            return
        self.initial_root_predictor = nn.Sequential(nn.Linear(self.latent_dim*2,256),nn.SiLU(),nn.Linear(256,9))
        # Position (pelvis xyz) + root 6D in frame-0 object coordinates.
        with torch.no_grad():
            self.initial_root_predictor[-1].bias[3:] = torch.tensor([1.,0.,0.,0.,1.,0.])
        self.initial_root_project = nn.Sequential(nn.Linear(9,128),nn.SiLU(),nn.Linear(128,self.latent_dim))
        self.last_initial_prediction = None

    def transition_condition(self, condition, object_features, data):
        features,_,_,_ = contact_context(data,self.transition_phase_frames)
        context = self.contact_context_project(features.to(condition))
        condition = condition + context
        object_features = object_features + context
        if not self.initial_root_enabled:
            return condition, object_features
        mask = data.get('frame_valid',torch.ones_like(condition[...,0])).to(condition)
        pooled = (condition*mask[...,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        first = (mask>.5).to(torch.int64).argmax(1)
        initial = self.initial_root_predictor(torch.cat([condition[torch.arange(len(first),device=first.device),first],pooled],-1))
        self.last_initial_prediction = initial
        # Optional user condition, never populated from evaluation GT.
        supplied = data.get('initial_root_condition')
        if supplied is not None:
            if supplied.shape != initial.shape or not torch.isfinite(supplied).all():
                raise ValueError('initial_root_condition must be finite Bx9: local pelvis xyz + root 6D')
            initial = supplied.to(initial)
        embed = self.initial_root_project(initial)[:,None,:]
        return condition+embed, object_features+embed

    def transition_losses(self, x, gt, data, t, native=None, target_native=None):
        if not self.transitions_enabled:
            return {}
        B,T = x.shape[:2]
        frame = data.get('frame_valid',torch.ones_like(x[...,0])).to(x)
        root_position, root_rotation = self.world_root(x,data,native=native)
        rot = self.rotations(x)
        if native is None:
            native = self.smpl(x[...,self.pose_dim:self.pose_dim+10].reshape(-1,10),matrix_to_axis_angle(rot).reshape(-1,self.pose_axis_dim),
                               x[...,self.pose_dim+10:self.param_dim].reshape(-1,3),joints_only=True).reshape(B,T,-1,3)
        with torch.no_grad():
            target_rot = self.rotations(gt)
            if target_native is None:
                target_native = self.smpl(gt[...,self.pose_dim:self.pose_dim+10].reshape(-1,10),matrix_to_axis_angle(target_rot).reshape(-1,self.pose_axis_dim),
                                         gt[...,self.pose_dim+10:self.param_dim].reshape(-1,3),joints_only=True).reshape(B,T,-1,3)
                target_position,target_rotation = self.world_root(gt,data)
            else:
                target_position,target_rotation = self.world_root(gt,data,native=target_native)
        # Native palms, not auxiliary Halpe indices. Express relative to pelvis
        # in WORLD axes so moving/rotating objects do not corrupt velocities.
        obj_rot = data.get('motion_frame', data['obj_pose'])[...,:3,:3]
        hand_native=native
        if getattr(self,'round6_enabled',False):
            from mix.motion.gait.interaction_losses import scoped_hand_input
            from utils.body import native_from_motion
            _,hand_native=native_from_motion(self,scoped_hand_input(self,x),vertices=False)
        hand_rel = torch.einsum('btij,bthj->bthi',obj_rot,hand_native[:,:,list(self.palm_joint_indices)]-hand_native[:,:,:1])
        target_rel = torch.einsum('btij,bthj->bthi',obj_rot,target_native[:,:,list(self.palm_joint_indices)]-target_native[:,:,:1])
        window = release_window(data,self.release_before_frames,self.release_after_frames).to(x)
        body_window = window.amax(-1)*frame
        start = ((frame.cumsum(1)<=self.initial_supervision_frames)&(frame>.5)).to(x)
        pair = frame[:,1:]*frame[:,:-1]
        hand_pair = torch.maximum(window[:,1:],window[:,:-1])*pair[...,None]
        hand_window=window
        if data.get('_hand_fit_screened',False):
            hand_window=window*data['wrist_label_valid']
            hand_pair=hand_pair*data['wrist_label_valid'][:,1:]*data['wrist_label_valid'][:,:-1]
        def reduce(value,mask):
            weight = self.time_weight(t).reshape(B,*([1]*(value.ndim-1)))
            return (value*mask*weight).sum()/mask.sum().clamp_min(1.)
        values = {
            'initial_position':reduce((root_position-target_position).abs().mean(-1),start),
            'initial_rotation':reduce((root_rotation-target_rotation).square().sum((-1,-2))/8,start),
            'release_hand_position':reduce((hand_rel-target_rel).abs().mean(-1),hand_window),
            'release_hand_velocity':reduce(((hand_rel[:,1:]-hand_rel[:,:-1])-(target_rel[:,1:]-target_rel[:,:-1])).abs().mean(-1),hand_pair),
            'release_body_rotation':reduce((rot[:,:,1:22]-target_rot[:,:,1:22]).square().sum((-1,-2)).mean(-1)/8,body_window),
            'release_root_position':reduce((root_position-target_position).abs().mean(-1),body_window),
            'release_root_velocity':reduce(((root_position[:,1:]-root_position[:,:-1])-(target_position[:,1:]-target_position[:,:-1])).abs().mean(-1),torch.maximum(body_window[:,1:],body_window[:,:-1])*pair),
        }
        if data.get('_hand_fit_screened',False):
            from mix.motion.gait.hand_fit import wrist_target_mean
            values['release_body_rotation']=reduce(wrist_target_mean((rot[:,:,1:22]-target_rot[:,:,1:22]).square().sum((-1,-2))/8,data),body_window)
        if not self.initial_root_enabled:
            if getattr(self, 'walk_revised_enabled', False):
                from mix.motion.gait.walk_revised import upper_body_mean
                values['release_body_rotation'] = reduce(upper_body_mean(
                    (rot[:,:,1:22]-target_rot[:,:,1:22]).square().sum((-1,-2))/8,data),body_window)
            return {name+'_loss':values[name]*getattr(self,name+'_weight') for name in self.transition_names}
        first = (frame>.5).long().argmax(1)
        batch = torch.arange(B,device=x.device)
        prediction = self.last_initial_prediction
        if prediction is None:
            raise RuntimeError('Build transition conditions before computing transition losses')
        predicted_rot = rotation_6d_to_matrix(prediction[:,3:])
        first_mask = frame.any(1).to(x)
        values['initial_prediction_position'] = reduce((prediction[:,:3]-target_native[batch,first,0]).abs().mean(-1),first_mask)
        values['initial_prediction_rotation'] = reduce((predicted_rot-target_rot[batch,first,0]).square().sum((-1,-2))/8,first_mask)
        a,b = prediction[:,3:6],prediction[:,6:9]
        geometry = (a.norm(dim=-1)-1).square()+(b.norm(dim=-1)-1).square()+(a*b).sum(-1).square()
        values['initial_prediction_geometry'] = reduce(geometry,first_mask)
        return {name+'_loss':values[name]*getattr(self,name+'_weight') for name in self.transition_names}
