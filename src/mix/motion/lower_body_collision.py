"""Full lower-body clearance, including direct horizontal root-plan teaching.

No extra FK or rollout, no hand/arm penalty and no contact-phase switch.
Sampling uses these same regions through the existing feasibility guard.
"""
import torch
from torch.nn import functional as F
from mix.motion.objectives.object_penetration import body_region_indices
from mix.motion.objectives.raw_constraints import robust, reduce_channels

VERSION = 'v52_lower_body_root_clearance'
REGIONS = ('torso', 'left_thigh', 'right_thigh', 'left_shin', 'right_shin',
           'left_foot', 'right_foot', 'pelvis')
ROOT_LOSS = 'v52_root_body_clearance_loss'


def surface_indices(body):
    ids, groups = body_region_indices(body, 64, .10, extended=True)
    selections = [ids[groups == g] for g in (0, 1, 2, 7, 8, 9, 10)]
    # Pelvis has its own quota: it must not compete with the entire torso
    # for 64 farthest-point samples.
    candidates = (body.lbs_weights.argmax(-1) == 0).nonzero().flatten()
    template = body.v_template[candidates]
    chosen = [0]
    nearest = (template-template[0]).square().sum(-1)
    for _ in range(1, min(64, len(candidates))):
        index = int(nearest.argmax())
        chosen.append(index)
        nearest = torch.minimum(nearest, (template-template[index]).square().sum(-1))
    selections.append(candidates[torch.tensor(chosen, device=candidates.device)])
    return torch.cat(selections), torch.cat([torch.full_like(v, i) for i, v in enumerate(selections)])


def clearance_cost(depth, valid):
    # Keep each actor/frame and both mean coverage and worst region pressure.
    value = robust(depth/.03)
    return reduce_channels(.5*value.mean(-1)+.5*value.amax(-1), valid)


def root_plan_state(state, plan, data):
    """Place detached body offsets at predicted root; learn XZ, not leg twist.

    All points use motion-frame coordinates, root plans use world coordinates.
    No recorded human trajectory is used for this geometric objective.
    """
    from mix.motion.gait.locomotion import world_points
    frame = data['motion_frame']
    points_world = world_points(state['body_points'], data).detach()
    offsets = points_world-state['world'][:, :, 0, None].detach()
    horizontal = plan*plan.new_tensor([1., 0., 1.]) + plan.detach()*plan.new_tensor([0., 1., 0.])
    points_world = offsets+horizontal[:, :, None]
    local = torch.einsum('btji,btnj->btni', frame[..., :3, :3],
                         points_world-frame[..., None, :3, 3])
    result=dict(state, body_points=local)
    if state.get('volume_collision_v53', False):
        # The centre-line geometry follows exactly the same detached body
        # placement as the skin, so only the horizontal plan learns escape.
        offsets_world=state['world'].detach()-state['world'][:,:,0,None].detach()
        result['world']=offsets_world+horizontal[:,:,None]
    if 'foot_volume_v54' in state:
        result['foot_volume_v54']=(state['foot_volume_v54'].detach()
            -state['world'][:,:,0,None,None].detach()+horizontal[:,:,None,None])
    if 'foot_box_v54' in state:
        centre,axes,half=state['foot_box_v54']
        result['foot_box_v54']=(centre.detach()-state['world'][:,:,0,None].detach()+horizontal[:,:,None],axes.detach(),half)
    return result


def root_clearance_loss(model, state, data):
    from mix.motion.feasible import body_depth
    placed = root_plan_state(state, model.last_motion_plan['position'], data)
    loss=2*clearance_cost(body_depth(placed, data), data['frame_valid'])
    if state.get('volume_collision_v53',False):
        from mix.motion.volume_collision import horizontal_escape
        fine=dict(data)
        if 'training_body_collision_grid' in data:
            for name in ('grid','lo','hi','scale','watertight'):
                fine['collision_'+name]=data['training_body_collision_'+name]
        shift,depth=horizontal_escape(placed['world'].detach(),fine,placed.get('volume_radii_v53'))
        goal=placed['world'][:,:,0].detach()+shift
        error=(placed['world'][:,:,0]-goal)[...,[0,2]]
        loss+=2*reduce_channels(robust(error/.08),data['frame_valid']*(depth>.02))
    return loss
