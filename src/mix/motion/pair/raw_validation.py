import torch

from mix.motion.objectives.raw_constraints import native_raw, contact_geometry, contact_targets, chain_features

from utils.foot_geometry import raw_rotations

from mix.motion.gait.locomotion import world_points

@torch.no_grad()
def sample(model, data, steps=20, seed=1000):
    from model.backbone import NewMotionModel
    if steps < 1:
        raise ValueError('Sampling steps must be positive')
    was_training = model.training
    model.eval()
    try:
        device = data['frame_valid'].device
        b, t = data['frame_valid'].shape
        gen = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn(b,t,model.input_feats,device=device,generator=gen)
        for i in range(steps):
            x = x-model._predict_velocity(x,data,x.new_full((b,),1-i/steps))/steps
        # Explicit base decoder avoids the legacy foot projection even for
        # the baseline checkpoint, so the comparison is genuinely raw/raw.
        return NewMotionModel._decode_motion(model,x,frame_valid=data['frame_valid'])
    finally:
        model.train(was_training)

def stats(value, mask):
    selected = value[mask > .5]
    if not selected.numel():
        return dict(count=0,mean=None,p95=None,max=None)
    return dict(count=selected.numel(),mean=float(selected.mean()),
                p95=float(torch.quantile(selected,.95)),max=float(selected.max()))

@torch.no_grad()
def metrics(model,motion,data):
    from mix.motion.objectives.posture_constraints import pair_depth
    from mix.motion.objectives.body_self_collision import scoped_body_self_collision
    from utils.foot_geometry import coordinates
    from utils.rotation_conversions import matrix_to_axis_angle
    valid = data['frame_valid']
    native = native_raw(model,motion)
    world = world_points(native,data)
    truth = world_points(data['native_joints'],data)
    state = contact_geometry(model,motion,contact_targets(data))
    r = raw_rotations(motion)[:,:,:22]
    gt = raw_rotations(model._encode_motion(data))[:,:,:22]
    angle = torch.acos(((r.transpose(-1,-2)@gt).diagonal(dim1=-1,dim2=-2).sum(-1).sub(1)/2).clamp(-1,1))
    delta = r[:,:-1].transpose(-1,-2)@r[:,1:]
    angular_step = torch.acos((delta.diagonal(dim1=-1,dim2=-2).sum(-1).sub(1)/2).clamp(-1,1))
    gt_delta=gt[:,:-1].transpose(-1,-2)@gt[:,1:]
    gt_angular_step=torch.acos((gt_delta.diagonal(dim1=-1,dim2=-2).sum(-1).sub(1)/2).clamp(-1,1))
    local = (r[:,:,:1].transpose(-1,-2)@(native-native[:,:,:1])[...,None]).squeeze(-1)
    glocal = (gt[:,:,:1].transpose(-1,-2)@(data['native_joints']-data['native_joints'][:,:,:1])[...,None]).squeeze(-1)
    plane = (chain_features(local)[2]-chain_features(glocal)[2]).norm(dim=-1)
    root_step = torch.diff(world[:,:,0],dim=1).norm(dim=-1)
    root_step_error = torch.diff(world[:,:,0]-truth[:,:,0],dim=1).norm(dim=-1)
    residual_step = torch.diff(state['residual'],dim=1).norm(dim=-1)
    # Decode sole vertices directly: the old model.rotations() would silently
    # project the baseline feet and make a raw comparison misleading.
    output=model.smpl.output(motion[...,312:322].reshape(-1,10),
        matrix_to_axis_angle(raw_rotations(motion)).reshape(-1,156),motion[...,322:325].reshape(-1,3))
    vertices=output.vertices.reshape(*motion.shape[:2],-1,3)
    ground=torch.as_tensor(data['ground_height'],device=motion.device,dtype=motion.dtype)
    if ground.ndim==1:ground=ground[:,None]
    sole=torch.stack([world_points(vertices[:,:,ids],data)[...,1].amin(-1)
        for ids in (model.left_foot_vertices,model.right_foot_vertices)],-1)-ground[...,None]
    del output,vertices
    pair_penetration=pair_depth(world).amax((-1,-2)).repeat_interleave(2,0)
    self_penetration=scoped_body_self_collision(world).amax(-1)
    foot_radius=coordinates(raw_rotations(motion),model.foot_pose_center,model.foot_pose_radius).norm(dim=-1)
    rows=[]
    for b in range(len(motion)):
        mask=valid[b]>.5;pair=mask[1:]&mask[:-1]
        hands=[]
        for h in range(2):
            active=state['active'][b,:,h]>.5
            d=state['distance'][b,:,h]
            hands.append(dict(hand=('left','right')[h],anchor_distance_m=stats(d,active),
                within_1cm_rate=float((d[active]<=.01).float().mean()) if active.any() else None,
                exterior_rate=float((state['side'][b,:,h][active]>=-model.hand_penetration_tolerance_m).float().mean()) if active.any() else None,
                residual_slip_m_per_frame=stats(residual_step[b,:,h],active[1:]&active[:-1])))
        phases={}
        active=state['active'][b].amax(-1)>.5
        transition=torch.zeros_like(active)
        if len(active)>1:
            changed=active[1:]!=active[:-1]
            transition[:-1]|=changed;transition[1:]|=changed
        for name,m in [('contact',mask&active),('noncontact',mask&~active),('transition',mask&transition)]:
            phases[name]=dict(body_rotation_error_rad=stats(angle[b].amax(-1),m),
                              root_error_m=stats((world[b,:,0]-truth[b,:,0]).norm(dim=-1),m))
        rows.append(dict(actor=b,root_error_m=stats((world[b,:,0]-truth[b,:,0]).norm(dim=-1),mask),
            root_step_m=stats(root_step[b],pair),root_step_error_m=stats(root_step_error[b],pair),
            body_rotation_error_rad=stats(angle[b, :, 1:].amax(-1),mask),
            angular_step_max_joint_rad=stats(angular_step[b,:,1:].amax(-1),pair),
            angular_step_excess_rad=stats((angular_step[b,:,1:]-gt_angular_step[b,:,1:]).clamp_min(0).amax(-1),pair),
            bend_plane_error=stats(plane[b].amax(-1),mask),hands=hands,phases=phases,
            floor_penetration_m=stats((-sole[b]).clamp_min(0).amax(-1),mask),
            self_penetration_m=stats(self_penetration[b],mask),pair_penetration_m=stats(pair_penetration[b],mask),
            foot_limit_outside_fraction=float((foot_radius[b,mask]>1.00001).float().mean()),
            foot_limit_max_radius=float(foot_radius[b,mask].max())))
    return rows

def summarize(rows):
    def maximum(key,stat='max'):
        return max((r[key][stat] for r in rows if r[key][stat] is not None),default=0.)
    hands=[h for r in rows for h in r['hands'] if h['anchor_distance_m']['count']]
    # Absolute gates are deliberately explicit and editable, NOT trained on
    # the test set. 1cm is the existing physical anchor tolerance; 10cm is the
    # contact-label definition and must never replace this pass criterion.
    summary=dict(worst_actor_root_mean_m=maximum('root_error_m','mean'),
        max_root_step_m=maximum('root_step_m'),max_root_step_error_m=maximum('root_step_error_m'),
        worst_hand_anchor_mean_m=max((h['anchor_distance_m']['mean'] for h in hands),default=None),
        worst_hand_anchor_p95_m=max((h['anchor_distance_m']['p95'] for h in hands),default=None),
        minimum_hand_within_1cm_rate=min((h['within_1cm_rate'] for h in hands),default=None),
        worst_actor_rotation_mean_rad=maximum('body_rotation_error_rad','mean'),
        max_joint_angular_step_rad=maximum('angular_step_max_joint_rad'),
        max_joint_angular_step_excess_rad=maximum('angular_step_excess_rad'),
        worst_bend_plane_mean=maximum('bend_plane_error','mean'),
        max_floor_penetration_m=maximum('floor_penetration_m'),
        max_self_penetration_m=maximum('self_penetration_m'),
        max_pair_penetration_m=maximum('pair_penetration_m'),
        max_foot_outside_fraction=max(r['foot_limit_outside_fraction'] for r in rows))
    gates=dict(root_jump=summary['max_root_step_error_m']<=.05,
        contact=bool(hands) and summary['worst_hand_anchor_p95_m']<=.03 and summary['minimum_hand_within_1cm_rate']>=.8,
        pose=summary['worst_actor_rotation_mean_rad']<=.5 and summary['max_joint_angular_step_excess_rad']<=.3,
        ground=summary['max_floor_penetration_m']<=.01,
        collision=summary['max_self_penetration_m']<=.03 and summary['max_pair_penetration_m']<=.03,
        feet=summary['max_foot_outside_fraction']<=.01)
    summary['gates']=gates;summary['quality_approved']=all(gates.values())
    summary['selection_score']=(summary['worst_actor_root_mean_m']+summary['max_root_step_error_m']+
        3*(summary['worst_hand_anchor_mean_m'] or 0.)+summary['worst_actor_rotation_mean_rad']+summary['worst_bend_plane_mean']+
        5*(summary['max_floor_penetration_m']+summary['max_self_penetration_m']+summary['max_pair_penetration_m']))
    return summary

@torch.no_grad()
def validate(model,dataset,steps=20,contact_kind='pred'):
    from mix.motion.device import to_device
    from mix.motion.checkpoint_io import inference
    rows=[]
    for index,(pair,row) in enumerate(zip(dataset['pairs'],dataset['rows'])):
        data=to_device(pair)
        if contact_kind=='gt':
            data=dict(data,**{'conditioning_contact_'+k:data['contact_'+k] for k in ('points','normals','valid')})
        elif contact_kind!='pred':
            raise ValueError('Contact kind must be gt or pred')
        motion=sample(model,inference(data),steps,1000+index)
        for actor in metrics(model,motion,data):
            rows.append(dict(source_id=row['source_id'],window=index,**actor))
    return dict(actors=rows,summary=summarize(rows),sampling_steps=steps,seed_base=1000,contact_kind=contact_kind,
                raw_before_solver=True,foot_projection=False,inference_gt_supplied=False,
                temporal_units='per recorded frame; independent of playback FPS')

def validate_both(model,dataset,steps=20):
    pred=validate(model,dataset,steps,'pred')
    gt=validate(model,dataset,steps,'gt')
    result=dict(pred)
    result['gt_contact_validation']=gt
    result['summary']=dict(pred['summary'])
    result['summary']['gt_quality_approved']=gt['summary']['quality_approved']
    result['summary']['quality_approved']=pred['summary']['quality_approved'] and gt['summary']['quality_approved']
    result['summary']['selection_score']=max(pred['summary']['selection_score'],gt['summary']['selection_score'])
    return result
