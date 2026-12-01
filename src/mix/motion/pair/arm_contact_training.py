import torch

from mix.motion.pair.natural_arm import JOINTS, TRAIN_WEIGHTS

def project_arm_gradient(secondary, primary, active, valid):
    result=secondary.clone();conflicts=[];after=[];retained=[]
    for side,joints in enumerate(JOINTS):
        ids=torch.tensor([6*j+k for j in joints for k in range(6)],device=secondary.device)
        g=secondary[...,ids];c=primary[...,ids]
        dot=(g*c).sum(-1)
        mask=(active[...,side]>.5)&(valid>.5)
        conflicting=(dot<0)&mask
        scale=torch.where(conflicting,dot/c.square().sum(-1).clamp_min(1e-20),torch.zeros_like(dot))
        projected=g-scale[...,None]*c
        result[...,ids]=projected
        conflicts.append((conflicting.sum()/mask.sum().clamp_min(1)).float())
        after.append(torch.relu(-(projected*c).sum(-1))*mask)
        retained.append(projected.norm()/g.norm().clamp_min(1e-12))
    metrics=dict(arm_contact_guard_enabled=1.,arm_contact_conflict_fraction=float(torch.stack(conflicts).mean()),
        arm_contact_opposition_after_max=float(torch.stack(after).max()),
        arm_gradient_retained_ratio=float(torch.stack(retained).mean()))
    return result,metrics

def protected_base(losses,motion,data,scope='expanded_v22'):
    if scope not in ('expanded_v22','natural_arm_v18_only'):
        raise ValueError('Unknown arm contact guard scope: '+scope)
    keys={'posture_'+k+'_loss' for k in TRAIN_WEIGHTS}
    if 'raw22_chain_direction_loss' in losses and scope=='expanded_v22':
        keys.intersection_update(losses)
        # V22 adds coupled arm/joint supervision. Protect those new gradients
        # as well; otherwise only the old V18 prior has contact priority.
        keys.update('raw22_'+k+'_loss' for k in ('chain_direction','bend_plane',
            'joint_rotation','joint_velocity','joint_acceleration'))
        keys.update(k for k in ('posture_body_rotation_loss','posture_body_angular_velocity_loss',
            'posture_body_angular_acceleration_loss','pose_l1_loss') if k in losses)
    if not keys<=losses.keys() or 'v10_contact_loss' not in losses:
        raise RuntimeError('Natural-arm or contact loss missing from training')
    natural=sum(losses[k] for k in keys)
    primary=losses['v10_contact_loss']
    active=data['contact_valid'].reshape(*data['frame_valid'].shape,2)
    if not (active>.5).any():
        return sum(losses.values()),dict(arm_contact_guard_enabled=1.,arm_contact_conflict_fraction=0.,
            arm_contact_opposition_after_max=0.,arm_gradient_retained_ratio=1.)
    g=torch.autograd.grad(natural,motion,retain_graph=True)[0]
    c=torch.autograd.grad(primary,motion,retain_graph=True)[0]
    projected,metrics=project_arm_gradient(g,c,active,data['frame_valid'])
    surrogate=(motion*projected.detach()).sum()
    # Preserve the original scalar value for logging and finite-loss checks;
    # only its backward path changes.
    guarded=natural.detach()+surrogate-surrogate.detach()
    return sum(v for k,v in losses.items() if k not in keys)+guarded,metrics
