"""Opt-in shared stance bands and reciprocal mesh contact (hands excluded).

The discrete nearest face, sign and barycentric coordinates are teachers;
the selected live body triangle retains its gradient. Object -> body queries
complement body -> object SDF queries, particularly for thin chair seats.
"""
from functools import lru_cache
import math
import numpy as np
import torch
from utils.hand_geometry import transform_points, motion_frame

DEFAULTS = dict(clearance_m=.01, band_weight=10., reverse_weight=8.,
                reverse_scale_m=.05, object_samples=192, train_stride=6,
                feedback_points_per_frame=12, solver_weight=8., gpu_queries=False,
                side_weight=0., side_scale_m=.10, side_tolerance_m=.03,
                plan_use_gt_pose=False)
NAMES = ('plan_shared_spacing', 'generated_shared_spacing', 'plan_reverse_collision', 'body_reverse_collision')


def enabled(model):
    return getattr(model, 'unified_body_spacing_enabled', False)


def init(model, config):
    model.unified_body_spacing_enabled = bool(getattr(config, 'unified_body_spacing_enabled', False))
    model.unified_body_spacing_settings = dict(DEFAULTS)
    supplied = getattr(config, 'unified_body_spacing_settings', {})
    if set(supplied)-set(DEFAULTS):
        raise ValueError('Unknown unified body spacing settings')
    model.unified_body_spacing_settings.update(supplied)
    cfg = model.unified_body_spacing_settings
    if not all(math.isfinite(v) and v >= 0 for v in cfg.values()):
        raise ValueError('Invalid unified body spacing setting')
    if min(cfg['reverse_scale_m'],cfg['side_scale_m'], cfg['object_samples'], cfg['train_stride'], cfg['feedback_points_per_frame']) <= 0:
        raise ValueError('Positive sample counts and scale required')
    if not enabled(model):
        return
    if not model.spacing_enabled or not model.generated_spacing_enabled:
        raise ValueError('Unified spacing requires decoded GT spacing geometry')
    model.posture_loss_names += NAMES
    body = model.smpl.model
    faces = torch.as_tensor(np.asarray(body.faces,dtype=np.int64), device=body.v_template.device, dtype=torch.long)
    # Only torso, thighs and arms. Every triangle vertex must be hand-free;
    # wrist neighbourhood stays out of this additional collision objective.
    dominant = body.lbs_weights.argmax(-1)
    joints = dominant.new_tensor([0,3,6,9,13,14,1,2,16,17,18,19])
    safe = (dominant[:,None] == joints[None]).any(-1)
    safe &= body.lbs_weights[:,20:22].sum(-1) + body.lbs_weights[:,25:].sum(-1) < 1e-5
    wrists = (body.J_regressor @ body.v_template)[[20,21]]
    safe &= torch.cdist(body.v_template, wrists).amin(-1) > model.object_penetration_wrist_exclusion_radius_m
    model.register_buffer('reciprocal_faces', faces, persistent=False)
    model.register_buffer('reciprocal_face_allowed', safe[faces].all(-1), persistent=False)
    ff=faces.cpu().numpy();counts=np.bincount(ff.reshape(-1),minlength=len(body.v_template))
    adjacency=np.full((len(counts),int(counts.max())),-1,np.int64);cursor=np.zeros_like(counts)
    for i,face in enumerate(ff):
        for j in face:adjacency[j,cursor[j]]=i;cursor[j]+=1
    model.register_buffer('reciprocal_vertex_faces',torch.as_tensor(adjacency,device=faces.device),persistent=False)


@lru_cache(maxsize=128)
def _samples(path, count):
    from mix.motion.gait.mesh_collision_audit import load_mesh
    return sample_mesh(load_mesh(path), count)


def sample_mesh(mesh, count):
    """Deterministic surface coverage; immutable samples can be reused."""
    v = np.asarray(mesh.vertices)
    f = np.asarray(mesh.faces)
    pool = np.concatenate((v, v[f].mean(1)), 0)
    if len(pool) > 4096:
        pool = pool[np.linspace(0, len(pool)-1, 4096).astype(int)]
    selected = [0]
    distance = np.square(pool-pool[0]).sum(-1)
    for _ in range(1, min(count,len(pool))):
        k = int(distance.argmax());selected.append(k)
        distance = np.minimum(distance, np.square(pool-pool[k]).sum(-1))
    return pool[selected].astype(np.float64)


def object_samples(data, count, like):
    key = '_reciprocal_surface_'+str(count)
    if key not in data:
        mesh = data.get('_round6_mesh')
        paths = data.get('object_mesh_path')
        if mesh is not None:
            points = [sample_mesh(mesh,count)] * len(like)
        elif paths is not None:
            if isinstance(paths,str): paths=[paths]
            points = [_samples(str(p),count) for p in paths]
        else:
            raise ValueError('Reciprocal body collision requires the actual object mesh')
        # Meshes may contain fewer points than requested. Repeat, never pad at origin.
        points = [p[np.arange(count)%len(p)] for p in points]
        data[key] = torch.as_tensor(np.stack(points),device=like.device,dtype=like.dtype)
    points = data[key][:,None].expand(-1,like.shape[1],-1,-1)
    return transform_points(points, data['obj_pose'], motion_frame(data))


@torch.no_grad()
def feedback_exact(model, vertices, data, stride=1):
    """Exact mesh sign/nearest triangles on sparse object surface samples."""
    import igl
    cfg = model.unified_body_spacing_settings
    points = object_samples(data,int(cfg['object_samples']),vertices)
    faces = model.reciprocal_faces.cpu().numpy()
    allowed = model.reciprocal_face_allowed.cpu().numpy()
    # Transfer only queried frames, especially the few GPU-ambiguous frames.
    valid_tensor = data['frame_valid'] > .5
    selected = torch.zeros_like(valid_tensor)
    selected[:, ::stride] = valid_tensor[:, ::stride]
    ids = selected.nonzero()
    vv = vertices.detach()[ids[:, 0], ids[:, 1]].cpu().numpy().astype(np.float64)
    pp = points[ids[:, 0], ids[:, 1]].cpu().numpy().astype(np.float64)
    valid = valid_tensor.cpu().numpy()
    records=[];depths=np.zeros(valid.shape);unknown=0
    from mix.motion.gait.reciprocal_cpu import query_frames
    indices = ids.cpu().tolist()
    queried = query_frames(vv, pp, indices, faces, allowed, cfg['clearance_m'],
                           int(cfg['feedback_points_per_frame']),
                           int(getattr(model, 'reciprocal_cpu_workers', 4)))
    for (b,t), (depth, count, rows) in zip(indices, queried):
        depths[b,t] = depth
        unknown += count
        records.extend(rows)
    result={'sampled_depth':torch.as_tensor(depths,device=vertices.device,dtype=vertices.dtype),
            'unknown':unknown,'checked_frames':int(valid[:,::stride].sum()),'stride':stride}
    for key,col,dtype in [('batch',0,torch.long),('frame',1,torch.long),('triangle',2,torch.long),
                          ('bary',3,vertices.dtype),('point',4,vertices.dtype),('normal',5,vertices.dtype)]:
        result[key]=torch.as_tensor(np.asarray([r[col] for r in records]),device=vertices.device,dtype=dtype)
        if key in ('triangle','bary','point','normal'):result[key]=result[key].reshape(-1,3)
    return result


def feedback(model,vertices,data,stride=1):
    if model.unified_body_spacing_settings['gpu_queries']:
        from mix.motion.gait.reciprocal_gpu import feedback_gpu
        return feedback_gpu(model,vertices,data,stride)
    return feedback_exact(model,vertices,data,stride)


def reciprocal_cost(model, vertices, feedback, motion=None):
    """Same live barycentric triangle residual in training and final repair."""
    B,T=vertices.shape[:2];cfg=model.unified_body_spacing_settings
    zero=vertices.sum((-1,-2))*0
    if not len(feedback['batch']): return zero
    b,t,tri=feedback['batch'],feedback['frame'],feedback['triangle']
    surface=(vertices[b[:,None],t[:,None],tri]*feedback['bary'][...,None]).sum(1)
    depth=torch.relu(((surface-feedback['point'])*feedback['normal']).sum(-1)+cfg['clearance_m'])
    from mix.motion.gait.root_workspace import cost
    values=cost(depth,cfg['reverse_scale_m'])
    index=b*T+t
    largest=vertices.new_zeros(B*T).scatter_reduce(0,index,values,reduce='amax',include_self=True)
    mean=vertices.new_zeros(B*T).scatter_add(0,index,values)/vertices.new_zeros(B*T).scatter_add(0,index,torch.ones_like(values)).clamp_min(1)
    result=(largest+mean).reshape(B,T)+zero
    if motion is not None and torch.is_grad_enabled() and result.requires_grad and motion.requires_grad:
        # SMPL pose-corrective blend shapes can carry small finger derivatives
        # even on a hand-free triangle. Restrict this objective's first-order
        # output gradient explicitly, without changing any other loss or doing
        # another full SMPL decode. These per-frame terms are frame-separable.
        grad=torch.autograd.grad(result.sum(),motion,retain_graph=True,allow_unused=True)[0]
        if grad is not None:
            scope=torch.zeros_like(motion)
            for j in (0,1,2,3,6,9,13,14,16,17,18,19):scope[...,j*6:(j+1)*6]=1
            scope[...,322:325]=1
            result=result.detach()+((motion-motion.detach())*grad.detach()*scope).sum(-1)
    return result


def band_cost(points,data,lower,upper):
    from mix.motion.gait.generated_spacing import spacing_distance
    from mix.motion.gait.hand_recovery import surface_recovery
    values=surface_recovery(points,data,torch.zeros_like(points),lower[...,None],distance_query=spacing_distance)
    gap=torch.where(values['known'],values['signed'],-values['signed'].abs()).amin(-1)
    return values['error'].amax(-1)+values['error'].mean(-1)+torch.relu(gap-upper).square()


def losses(model,x,gt,data,t,vertices,native,target_native):
    from mix.motion.gait.generated_spacing import generated_targets,position_scoped_geometry
    from mix.motion.gait.locomotion import world_points
    targets=generated_targets(model,gt,target_native,data)
    cfg=model.unified_body_spacing_settings
    torso,_=position_scoped_geometry(x,vertices[:,:,model.sparse_torso.ids],native,data)
    root=world_points(native.detach(),data)[:,:,0]
    shift=model.last_motion_plan['position']-root
    # Horizontal position-only planner correction, exactly as final-body branch.
    shift=shift*shift.new_tensor([1.,0.,1.])
    local=torch.einsum('btji,btj->bti',motion_frame(data)[...,:3,:3],shift)
    planned=torso.detach()+local[...,None,:]
    plan_vertices=vertices.detach()
    if cfg['plan_use_gt_pose']:
        # Same spacing target does not mean the planner should pay for noisy
        # execution articulation. Keep GT articulation fixed while testing a
        # predicted root; test the actual articulation in the generated arm.
        plan_shift=(model.last_motion_plan['position']-targets['root'])*shift.new_tensor([1.,0.,1.])
        local=torch.einsum('btji,btj->bti',motion_frame(data)[...,:3,:3],plan_shift)
        planned=targets['torso'].detach()+local[...,None,:]
        from utils.body import native_from_motion
        # Only sampled frames enter the reverse mesh term. Reuse immutable GT
        # meshes within this batch (ordinary supervision + rollout endpoint).
        stride = int(cfg['train_stride'])
        sampled_gt = gt[:, ::stride].detach()
        cached = data.get('_unified_sparse_gt_mesh')
        params = sampled_gt[..., :model.param_dim]
        if (cached is None or cached['model_id'] != id(model)
                or cached['params'].shape != params.shape
                or not torch.equal(cached['params'], params)):
            with torch.no_grad():
                mesh,_ = native_from_motion(model, sampled_gt)
            cached = dict(model_id=id(model), params=params.clone(), vertices=mesh.detach())
            data['_unified_sparse_gt_mesh'] = cached
        plan_vertices = cached['vertices']
    lower=targets['torso_lower'];upper=targets['torso_upper']
    mask=targets['torso_valid']*data['frame_valid']
    time=model.time_weight(t).reshape(len(x),1)
    def reduce(v,m):return (v*m*time).sum()/m.sum().clamp_min(1)
    fb=feedback(model,vertices,data,int(cfg['train_stride']))
    if cfg['plan_use_gt_pose']:
        stride = int(cfg['train_stride'])
        plan_data = dict(data)
        for key in ('frame_valid', 'obj_pose', 'motion_frame'):
            if key in data:
                plan_data[key] = data[key][:, ::stride]
        planned_vertices = plan_vertices + local[:, ::stride, None, :]
        plan_fb = feedback(model, planned_vertices, plan_data, 1)
    else:
        planned_vertices=plan_vertices.detach()+local[...,None,:]
        plan_fb=feedback(model,planned_vertices,data,int(cfg['train_stride']))
    sampled=torch.zeros_like(data['frame_valid']);sampled[:,::int(cfg['train_stride'])]=data['frame_valid'][:,::int(cfg['train_stride'])]
    # Replace, do not add to, the old proxy-stance objectives. Keeping the
    # immutable GT cache producer unchanged preserves its existing identity.
    plan_band=band_cost(planned,data,lower,upper)*cfg['band_weight']
    generated_band=band_cost(torso,data,lower,upper)*cfg['band_weight']
    if cfg['side_weight']:
        from mix.motion.gait.root_workspace import standoff_deficit,cost
        _,scoped=position_scoped_geometry(x,native[:,:,:1],native[:,:,:1],data)
        generated_root=world_points(scoped,data)[:,:,0]
        # Shared GT-side lower bound prevents a nearest thin surface from
        # rewarding escape to the wrong side. No hand target pulls this root.
        for predicted,which in ((model.last_motion_plan['position'],'plan'),(generated_root,'generated')):
            deficit=standoff_deficit(predicted,target_native,data,cfg['side_tolerance_m'])
            term=cost(deficit,cfg['side_scale_m'])*cfg['side_weight']
            if which=='plan':plan_band=plan_band+term
            else:generated_band=generated_band+term
    return dict(plan_torso_spacing_loss=x.sum()*0,plan_arm_workspace_loss=x.sum()*0,
                plan_shared_spacing_loss=reduce(plan_band,mask),
                generated_shared_spacing_loss=reduce(generated_band,mask),
                plan_reverse_collision_loss=reduce(reciprocal_cost(model,planned_vertices,plan_fb),sampled[:,::int(cfg['train_stride'])] if cfg['plan_use_gt_pose'] else sampled)*cfg['reverse_weight'],
                body_reverse_collision_loss=reduce(reciprocal_cost(model,vertices,fb,x),sampled)*cfg['reverse_weight'])


def solver_cost(model,x,vertices,native,data,fb):
    cfg=model.unified_body_spacing_settings
    from mix.motion.gait.generated_spacing import position_scoped_geometry
    torso,_=position_scoped_geometry(x,vertices[:,:,model.sparse_torso.ids],native,data)
    lower=torso.new_full(torso.shape[:2],cfg['clearance_m'])
    # No GT at inference. Same residual with the physical safety lower bound;
    # no fabricated GT stand-off target and no extra reach-pull term.
    band=band_cost(torso,data,lower,torch.full_like(lower,float('inf')))
    return cfg['band_weight']*band+cfg['solver_weight']*reciprocal_cost(model,vertices,fb,x)
