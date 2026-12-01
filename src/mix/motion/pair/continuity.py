import torch

from mix.motion.gait.toe_heel_integrated import segments

from utils.rotation_conversions import matrix_to_axis_angle,axis_angle_to_matrix

def contact_envelope(active,valid,radius=12):
    """Max (not sum) of quintic approach/release ramps inside valid spans."""
    result=active.to(valid).clone()*valid[...,None]
    for b,start,end in segments(valid):
        for side in range(active.shape[-1]):
            for _,a,z in segments(active[b:b+1,start:end,side].to(valid)):
                a+=start;z+=start;lo=max(start,a-radius);hi=min(end,z+radius)
                if a>lo:
                    u=(torch.arange(a-lo,device=valid.device,dtype=valid.dtype)+radius-(a-lo))/radius
                    ramp=u**3*(10+u*(-15+6*u))
                    result[b,lo:a,side]=torch.maximum(result[b,lo:a,side],ramp)
                if hi>z:
                    u=torch.arange(1,hi-z+1,device=valid.device,dtype=valid.dtype)/radius
                    ramp=1-u**3*(10+u*(-15+6*u))
                    result[b,z:hi,side]=torch.maximum(result[b,z:hi,side],ramp)
    return result

def blend_rotation(reference,target,weight):
    # The principal relative log avoids quaternion/axis-angle sign changes.
    angle=matrix_to_axis_angle(reference.transpose(-1,-2)@target)
    norm=angle.norm(dim=-1,keepdim=True)
    angle=torch.where(norm>torch.pi,angle*(1-2*torch.pi/norm.clamp_min(1e-8)),angle)
    return reference@axis_angle_to_matrix(angle*weight[...,None])

@torch.no_grad()
def audit(motion,valid,fps=30.):
    """Final per-person/per-joint jump gate, after ALL IK/ground operations."""
    from utils.foot_geometry import raw_rotations
    r=raw_rotations(motion)[:,:,:22]
    rows=[]
    for b,a,z in segments(valid):
        b,a,z=int(b),int(a),int(z)
        if z-a<2:continue
        delta=matrix_to_axis_angle(r[b,a:z-1].transpose(-1,-2)@r[b,a+1:z])
        norm=delta.norm(dim=-1,keepdim=True)
        delta=torch.where(norm>torch.pi,delta*(1-2*torch.pi/norm.clamp_min(1e-8)),delta)
        step=delta.norm(dim=-1)*180/torch.pi
        accel=torch.diff(delta,dim=0).norm(dim=-1)*fps**2
        speed=torch.diff(motion[b,a:z,322:325],dim=0).norm(dim=-1)*fps
        peak=step.amax(0);apeak=accel.amax(0) if len(accel) else torch.zeros_like(peak)
        passed=bool((peak<=35.).all() and (apeak<=600.).all() and speed.max()<=3.)
        rows.append(dict(actor=b,start=a,end=z,passed=passed,joint_step_max_deg=peak.tolist(),
            joint_angular_acceleration_max_radps2=apeak.tolist(),root_speed_max_mps=float(speed.max())))
    return dict(passed=all(r['passed'] for r in rows),actors=rows,
        limits=dict(joint_step_deg=35.,joint_angular_acceleration_radps2=600.,root_speed_mps=3.),
        scope='gross discontinuity gate, not a certificate of natural gait/contact/collision quality')
