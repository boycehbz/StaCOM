import torch

import torch.nn.functional as F

from utils.foot_geometry import raw_rotations

from mix.motion.gait.toe_heel_integrated import segments

from mix.motion.gait.trajectory_step_plan import yaw_axes

from utils.rotation_conversions import matrix_to_rotation_6d, axis_angle_to_matrix, matrix_to_axis_angle

VERSION = 'double_upper_body_v21'

@torch.no_grad()
def restore_torso(model, motion, data):
    """Use generated segment articulation, not the contact solver's backbend.

    Restore before reach/support planning, so all downstream targets account
    for the changed shoulders. Do not shift the root to hide this change.
    """
    reference = model.last_pre_solver_motion
    result = motion.clone()
    for j in (0, 3, 6, 9, 12, 15):
        result[..., j*6:(j+1)*6] = reference[..., j*6:(j+1)*6]
    from utils.body import native_from_motion
    from mix.motion.gait.locomotion import world_points
    from mix.motion.gait.gait_cycle_stability import smooth_array
    rot = raw_rotations(result)
    world = world_points(native_from_motion(model,result,vertices=False)[1],data)
    frame = data['motion_frame'][..., :3, :3]
    axes = yaw_axes(frame@rot[:, :, 0])
    torso = world[:, :, 12]-world[:, :, 0]
    pitch = torch.atan2((torso*axes[..., :, 2]).sum(-1),torso[...,1])
    # Generated references can themselves lean backwards. Correct only the
    # excess backbend before support planning; forward pickup bends remain.
    correction = (-pitch-5*torch.pi/180).clamp_min(0)
    for b,a,z in segments(data['frame_valid']):
        correction[b,a:z]=smooth_array(correction[b,a:z,None],15)[:,0].clamp_min(0)
    world_root = axis_angle_to_matrix(axes[..., :, 0]*correction[...,None])@frame@rot[:,:,0]
    result[...,:6]=matrix_to_rotation_6d(frame.transpose(-1,-2)@world_root)
    return result

@torch.no_grad()
def surface_reference(model, vertices, data):
    from mix.motion.gait.locomotion import world_points
    vertices = world_points(vertices, data).detach()
    faces = torch.as_tensor(model.smpl.faces.astype('int64'), device=vertices.device, dtype=torch.long)
    tri = vertices[:, :, faces]
    normals = torch.cross(tri[..., 1, :]-tri[..., 0, :], tri[..., 2, :]-tri[..., 0, :], dim=-1)
    vn = torch.zeros_like(vertices)
    for i in range(3):
        vn.index_add_(2, faces[:, i], normals)
    vn = F.normalize(vn, dim=-1)
    dominant = model.smpl.model.lbs_weights.argmax(-1)
    torso = torch.where(torch.isin(dominant, dominant.new_tensor([0, 3, 6, 9])))[0][::3]
    # Forearms + hands, including fingers. Upper arms close to the shoulder
    # attach to the torso and must not be treated as disconnected surfaces.
    hands = [torch.where(torch.isin(dominant, dominant.new_tensor(group)))[0][::5]
             for group in ([18, 20]+list(range(25, 40)), [19, 21]+list(range(40, 55)))]
    return dict(points=vertices[:, :, torso], normals=vn[:, :, torso], hands=hands)

def surface_depth(vertices, data, reference):
    from mix.motion.gait.locomotion import world_points
    vertices = world_points(vertices, data)
    b, t = vertices.shape[:2]
    values = []
    for hand in reference['hands']:
        query = vertices[:, :, hand]
        for other in (False, True):
            order = torch.arange(b, device=vertices.device)
            if other:
                if b % 2:
                    continue
                order = order.reshape(-1, 2).flip(1).flatten()
            points = reference['points'][order].flatten(0, 1)
            normals = reference['normals'][order].flatten(0, 1)
            q = query.flatten(0, 1)
            depth = []
            for start in range(0, len(q), 32):
                part = q[start:start+32]
                with torch.no_grad():
                    distance = torch.cdist(part.detach(), points[start:start+32])
                    nearest = distance.argmin(-1)
                idx = nearest[..., None].expand(-1, -1, 3)
                p = points[start:start+32].gather(1, idx)
                n = normals[start:start+32].gather(1, idx)
                delta = part-p
                signed = (delta*n).sum(-1)
                # Nearest oriented surface is local; do not extrapolate its
                # tangent plane to hands on a remote side of the scene.
                nearby = delta.detach().norm(dim=-1) < .16
                depth.append(F.relu(.004-signed)*nearby)
            values.append(torch.cat(depth).reshape(b, t, -1).amax(-1))
    # B,T,hand,own/partner. These maxima cannot cancel across hands/people.
    return torch.stack(values, -1).reshape(b, t, 2, 2)

def surface_loss(depth, valid):
    cost = (depth/.01).square()
    by_hand = (cost*valid[..., None, None]).sum(1)/valid.sum(1).clamp_min(1)[:, None, None]
    peak = (cost*valid[..., None, None]).amax(1)
    return by_hand.mean()+by_hand.max()+.25*peak.mean()

def global_rotations(rot, parents):
    out = [rot[:, :, 0]]
    for j in range(1, 22):
        out.append(out[parents[j]]@rot[:, :, j])
    return out

@torch.no_grad()
def settle_contacts(model,motion,data,iterations=100):
    """Position-primary arm update; body clearance in the redundant directions.

    Small corrections only; keep the best collision-admissible candidate.
    This cannot resolve a contact that is physically inside the torso.
    """
    from mix.motion.pair.contact_priority import hand_jacobian, task_step, apply_step
    from mix.motion.pair.arm_reference import gates
    from utils.body import native_from_motion
    from utils.distance import collision_values
    valid=data['frame_valid'];active=(data['contact_valid'].reshape(*valid.shape,2)>.5)&(valid[...,None]>.5)
    if not active.any():return motion
    base=motion.clone();v0,n0=native_from_motion(model,base)
    surface=surface_reference(model,v0,data)
    target=data['contact_points'].reshape(*valid.shape,2,3)
    normals=F.normalize(data['contact_normals'].reshape(*valid.shape,2,3),dim=-1)
    handids=[model.sparse_hands.ids[getattr(model.sparse_hands,'palm_'+str(s))] for s in (0,1)]
    attachment=[]
    for side,ids in enumerate(handids):
        selected=torch.zeros_like(valid,dtype=torch.long)+ids[0]
        for b,a,z in segments(active[:,:,side].to(valid)):
            err=(v0[b,a:z,ids]-target[b,a:z,side,None]-.004*normals[b,a:z,side,None]).square().sum(-1).mean(0)
            selected[b,a:z]=ids[err.argmin()]
        attachment.append(selected)
    attachment=torch.stack(attachment,-1)
    bi=torch.arange(len(base),device=base.device)[:,None,None]
    ti=torch.arange(base.shape[1],device=base.device)[None,:,None]
    gate=gates(active,valid,surface_depth(v0,data,surface).amax(-1))
    initial=v0[bi,ti,attachment]
    desired=initial+gate[...,None]*active[...,None]*(target+.004*normals-initial)
    # Extend corrections smoothly across release; keep one attachment during
    # active spans. No free-arm pose replacement at a binary contact boundary.
    for side in (0,1):
        for b,a,z in segments((~active[:,:,side]).to(valid)*valid):
            correction=desired-initial
            left=a>0 and bool(active[b,a-1,side]);right=z<base.shape[1] and bool(active[b,z,side])
            if left or right:
                lo=correction[b,a-1,side] if left else torch.zeros(3,device=base.device)
                hi=correction[b,z,side] if right else torch.zeros(3,device=base.device)
                u=torch.linspace(0,1,z-a+2,device=base.device)[1:-1];w=u**3*(10+u*(-15+6*u))
                desired[b,a:z,side]=initial[b,a:z,side]+((1-w[:,None])*lo+w[:,None]*hi)*gate[b,a:z,side,None]
    body0=surface_depth(v0,data,surface)
    def object_depth(vertices):
        return torch.stack([collision_values(vertices[:,:,ids],data,tolerance=.001)[0].amax(-1) for ids in handids],-1)
    obj0=object_depth(v0)
    parents=model.smpl.model.parents[:22].tolist()
    base_rot=raw_rotations(base)
    ids=[16,18,20,17,19,21]
    def score(vertices):
        e=(vertices[bi,ti,attachment]-desired).norm(dim=-1)
        hand=(e.square()*active).sum(1)/active.sum(1).clamp_min(1)
        return hand+.25*(e*active).amax(1).square()
    current=base.clone();best=base.clone();best_score=score(v0);accepted=0
    scale=torch.ones(len(base),2,device=base.device)
    for step_index in range(iterations):
        with torch.enable_grad():
            delta=torch.zeros(*valid.shape,2,9,device=base.device,requires_grad=True)
            trial=apply_step(current,delta);vertices,native=native_from_motion(model,trial)
            d=surface_depth(vertices,data,surface)
            rot=raw_rotations(trial)[:,:,ids]
            obj=object_depth(vertices)
            loss=surface_loss(d,valid)+10000*F.relu(obj-obj0-.001).square().mean()
            loss+=2*(rot-base_rot[:,:,ids]).square().mean()
            loss+=40*torch.diff(rot,n=2,dim=1).square().mean()
            gradient=torch.autograd.grad(loss,delta)[0]
        gradient=gradient/(gradient.norm(dim=-1,keepdim=True).clamp_min(1))*-.012
        vertices,native=native_from_motion(model,current)
        point=vertices[bi,ti,attachment]
        jac=hand_jacobian(raw_rotations(current),native,point,parents)[...,:3,:]
        error=desired-point;error*=.003/error.norm(dim=-1,keepdim=True).clamp_min(.003)
        step=task_step(jac,gradient,error,gate>0)
        step*=.025/step.norm(dim=-1,keepdim=True).clamp_min(.025)
        step*=gate[...,None]*scale[:,None,:,None]
        current=apply_step(current,step).detach()
        if step_index%4!=3:continue
        v,n=native_from_motion(model,current)
        d=surface_depth(v,data,surface)
        obj=object_depth(v)
        ok=(d<=body0+.003).all(1).all(-1)&(obj<=obj0+.002).all(1)
        candidate_rot=raw_rotations(current)[:,:,ids]
        reference_rot=base_rot[:,:,ids]
        deviation=matrix_to_axis_angle(reference_rot.transpose(-1,-2)@candidate_rot).norm(dim=-1).reshape(*valid.shape,2,3)
        ok=ok&(deviation<=deviation.new_tensor([.45,.45,.3])).all(1).all(-1)
        old_step=matrix_to_axis_angle(reference_rot[:,:-1].transpose(-1,-2)@reference_rot[:,1:]).norm(dim=-1).reshape(len(base),-1,2,3)
        new_step=matrix_to_axis_angle(candidate_rot[:,:-1].transpose(-1,-2)@candidate_rot[:,1:]).norm(dim=-1).reshape(len(base),-1,2,3)
        ok=ok&(new_step.amax(1)<=old_step.amax(1)*1.1+.01).all(-1)
        val=score(v)
        improved=ok&(val<best_score)
        best_six=best[...,:312].reshape(*valid.shape,52,6)
        current_six=current[...,:312].reshape(*valid.shape,52,6)
        for side in (0,1):
            arm=ids[side*3:(side+1)*3]
            best_six[:,:,arm]=torch.where(improved[:,side,None,None,None],current_six[:,:,arm],best_six[:,:,arm])
            current_six[:,:,arm]=torch.where(ok[:,side,None,None,None],current_six[:,:,arm],best_six[:,:,arm])
        best_score=torch.where(improved,val,best_score)
        accepted+=int(improved.sum())
        scale=torch.where(ok,scale,(scale*.5).clamp_min(1/64))
    model.last_v11_execution['upper_contact_settle_v21']=dict(accepted_candidates=accepted,
        position_objective_before=score(v0).tolist(),position_objective_after=best_score.tolist(),
        root_legs_torso_unchanged=True)
    return best

@torch.no_grad()
def stabilize_head(model, motion, data):
    """Fit final WORLD head motion with soft relative-neck regularization.

    Optimize only neck/head. Neither the hand task nor pelvis/support is moved.
    """
    from mix.motion.refinement.pose import project_rotation
    from mix.motion.gait.gait_cycle_stability import smooth_array
    base = raw_rotations(motion)
    parents = model.smpl.model.parents[:22].tolist()
    glob = global_rotations(base, parents)
    chest = glob[9].detach()
    frame = data['motion_frame'][..., :3, :3]
    world = frame@glob[15]
    target = world.clone()
    for b, a, z in segments(data['frame_valid']):
        target[b, a:z] = project_rotation(smooth_array(world[b, a:z], 21, endpoint=True))
    # Keep heading, softly reduce excessive roll/pitch rather than lock gaze.
    yaw = yaw_axes(target)
    tilt = matrix_to_axis_angle(yaw.transpose(-1, -2)@target)
    target = yaw@axis_angle_to_matrix(tilt*.65)
    local_target = frame.transpose(-1,-2)@target
    valid = data['frame_valid']
    with torch.enable_grad():
        delta = torch.zeros(*motion.shape[:2], 2, 3, device=motion.device, requires_grad=True)
        optimizer = torch.optim.Adam([delta], lr=.012)
        for _ in range(180):
            optimizer.zero_grad(set_to_none=True)
            r = axis_angle_to_matrix(delta)@base[:, :, [12, 15]]
            relative = r[:, :, 0]@r[:, :, 1]
            final = chest@relative
            tracking = (final-local_target).square().sum((-1, -2))
            pose = delta.square().sum((-1,-2))
            loss = ((4*tracking+.3*pose)*valid).sum()/valid.sum().clamp_min(1)
            pair = valid[:, 1:]*valid[:, :-1]
            triple = pair[:, 1:]*valid[:, :-2]
            if final.shape[1] > 2:
                loss += 12*(torch.diff(final, dim=1).square().sum((-1,-2))*pair).sum()/pair.sum().clamp_min(1)
                loss += 220*(torch.diff(final, n=2, dim=1).square().sum((-1,-2))*triple).sum()/triple.sum().clamp_min(1)
                loss += 10*(torch.diff(relative, n=2, dim=1).square().sum((-1,-2))*triple).sum()/triple.sum().clamp_min(1)
            loss.backward(); optimizer.step()
        r = axis_angle_to_matrix(delta.detach())@base[:, :, [12, 15]]
    result = motion.clone()
    for index, j in enumerate((12, 15)):
        result[..., j*6:(j+1)*6] = matrix_to_rotation_6d(r[:, :, index])
    return result

@torch.no_grad()
def audit(model, motion, data):
    from utils.body import native_from_motion
    from mix.motion.gait.locomotion import world_points
    vertices, native = native_from_motion(model, motion)
    ref = surface_reference(model, vertices, data)
    depth = surface_depth(vertices, data, ref)
    rot = raw_rotations(motion)
    glob = global_rotations(rot, model.smpl.model.parents[:22].tolist())
    world = world_points(native, data)
    heading = yaw_axes(data['motion_frame'][..., :3, :3]@rot[:, :, 0])[..., :, 2]
    torso = world[:, :, 12]-world[:, :, 0]
    pitch = torch.atan2((torso*heading).sum(-1), torso[..., 1])*180/torch.pi
    head = data['motion_frame'][..., :3, :3]@glob[15]
    steps = matrix_to_axis_angle(head[:, :-1].transpose(-1,-2)@head[:, 1:]).norm(dim=-1)*180/torch.pi
    rows = []
    for b in range(len(motion)):
        valid = data['frame_valid'][b] > .5
        mask = valid[:-1]&valid[1:]
        d = depth[b, valid]
        rows.append(dict(actor=b, backward_lean_max_deg=float((-pitch[b, valid]).clamp_min(0).max()),
            head_step_p95_deg=float(torch.quantile(steps[b, mask], .95)),
            head_step_max_deg=float(steps[b, mask].max()),
            head_step_mean_deg=float(steps[b, mask].mean()),
            surface_depth_peak_m_by_hand_body=d.amax(0).tolist(),
            surface_depth_p95_m_by_hand_body=torch.quantile(d,.95,dim=0).tolist(),
            surface_excess_gt1cm_fraction_by_hand_body=(d>.01).float().mean(0).tolist()))
    for row in rows:
        row['checks']=dict(surface=max(max(v) for v in row['surface_depth_peak_m_by_hand_body'])<=.01,
            backbend=row['backward_lean_max_deg']<=8.,
            head=row['head_step_max_deg']<=6. and row['head_step_p95_deg']<=4.)
        row['passed']=all(row['checks'].values())
    return dict(version=VERSION, actors=rows,passed=all(r['passed'] for r in rows),
        limits=dict(surface_proxy_depth_m=.01,backward_lean_deg=8.,head_step_deg=6.,head_step_p95_deg=4.),
        scope='diagnostic engineering thresholds, not medical limits; sampled surface proxy, not exact mesh collision or naturalness certificate')
