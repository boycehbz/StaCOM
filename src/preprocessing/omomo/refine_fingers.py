"""Geometry-refined fingers with fixed recorded body, explicitly pseudo targets."""
import torch
import torch.nn.functional as F
from utils.hand_geometry import SparseHandDecoder
from utils.distance import query_distance
from utils.body import palm_frames
from utils.rotation_conversions import axis_angle_to_matrix,matrix_to_rotation_6d,matrix_to_axis_angle,rotation_6d_to_matrix


def refine_fingers(smpl,sparse,data,iterations=12):
    pose=data['pose'].squeeze(2);B,T=pose.shape[:2]
    encoded=matrix_to_rotation_6d(axis_angle_to_matrix(pose.reshape(B,T,52,3))).flatten(-2)
    x=torch.cat((encoded,data['betas'].squeeze(2),data['trans'].squeeze(2),data['joints'].flatten(-2)),-1)
    base=axis_angle_to_matrix(pose[...,66:].reshape(B,T,30,3))
    delta=torch.zeros(B,T,30,3,device=x.device,requires_grad=True)
    wrist_delta=torch.zeros(B,T,2,3,device=x.device,requires_grad=True)
    wrist_base=axis_angle_to_matrix(pose[...,60:66].reshape(B,T,2,3))
    optimizer=torch.optim.Adam([delta,wrist_delta],lr=.035)
    active=data['contact_valid'].squeeze(2)*data['frame_valid'][...,None]
    target=data['contact_points'].squeeze(2)
    tipids=torch.stack([(sparse.ids==v).nonzero().flatten()[0] for v in smpl.tip_vertices])
    best=x.detach().clone();best_score=torch.full((B,T,2),float('inf'),device=x.device)
    def evaluate(candidate):
        vertices,native=sparse(smpl,candidate)
        palm=sparse.palms(vertices)
        signed,known=query_distance(vertices,data)
        tips=vertices[:,:,tipids].reshape(B,T,2,5,3)
        td=signed[:,:,tipids].reshape(B,T,2,5).abs()
        contact=td[...,0].square()+td[...,1:].topk(2,largest=False).values.square().mean(-1)
        depth=torch.stack([(torch.relu(-signed[:,:,sparse.side==h]-.002)*known[:,:,sparse.side==h]).amax(-1) for h in range(2)],-1)
        directions=F.normalize(tips-target[...,None,:],dim=-1)
        opposition=(directions[:,:,:,0,None]*directions[:,:,:,1:]).sum(-1)
        normal=palm_frames(native)[...,2]*sparse.normal_sign[None,None,:,None]
        alignment=(normal*data['contact_normals'].squeeze(2)).sum(-1)
        score=80*(palm-target).square().sum(-1)+20*contact+40*depth+.08*(1+alignment).square()+.02*torch.relu(opposition.topk(2,largest=False).values+.2).square().mean(-1)
        return score,td,depth,palm,opposition,known[:,:,tipids].reshape(B,T,2,5),alignment
    for _ in range(iterations):
        optimizer.zero_grad(set_to_none=True)
        candidate=x.clone();candidate[...,120:132]=matrix_to_rotation_6d(axis_angle_to_matrix(wrist_delta)@wrist_base).flatten(-2)
        candidate[...,132:312]=matrix_to_rotation_6d(axis_angle_to_matrix(delta)@base).flatten(-2)
        score,*_=evaluate(candidate)
        loss=(score*active).sum()/active.sum().clamp_min(1)+.01*delta.square().mean()+.02*wrist_delta.square().mean()
        pair=active[:,1:]*active[:,:-1]
        if T>1:loss+=.02*((delta[:,1:]-delta[:,:-1]).reshape(B,T-1,2,15,3).square().mean((-1,-2))*pair).mean()
        with torch.no_grad():
            better=score<best_score
            best[...,120:132]=torch.where(better.repeat_interleave(6,-1),candidate[...,120:132],best[...,120:132])
            best[...,132:312]=torch.where(better.repeat_interleave(90,-1),candidate[...,132:312],best[...,132:312])
            best_score=torch.minimum(best_score,score)
        loss.backward();optimizer.step()
        with torch.no_grad():
            delta.mul_((.9/delta.norm(dim=-1,keepdim=True).clamp_min(1e-8)).clamp(max=1))
            wrist_delta.mul_((.785/wrist_delta.norm(dim=-1,keepdim=True).clamp_min(1e-8)).clamp(max=1))
    with torch.no_grad():
        _,td,depth,palm,opposition,known,alignment=evaluate(best)
        supported=(td[...,0]<.025)&((td[...,1:]<.025).sum(-1)>=2)
        opposed=(opposition<-.2).sum(-1)>=2
        good=(depth<.005)&known.all(-1)&supported&opposed&(alignment<-.25)&((palm-target).norm(dim=-1)<.06)&(active>.5)
        # Require persistence, not one lucky frame. Contact-only frames do not
        # receive a false grasp label; keep relaxed statistical prior otherwise.
        persistent=good.clone()
        if T>2:persistent[:,1:-1]&=good[:,:-2]|good[:,2:]
        relaxed=matrix_to_rotation_6d(axis_angle_to_matrix(smpl.hand_mean.reshape(1,1,30,3).expand(B,T,-1,-1))).flatten(-2)
        best[...,120:132]=torch.where(persistent.repeat_interleave(6,-1),best[...,120:132],x[...,120:132])
        best[...,132:312]=torch.where(persistent.repeat_interleave(90,-1),best[...,132:312],relaxed)
        out=smpl.output(best[...,312:322].reshape(-1,10),matrix_to_axis_angle(rotation_6d_to_matrix(best[...,:312].reshape(-1,6))).reshape(-1,156),best[...,322:325].reshape(-1,3))
        data['pose']=matrix_to_axis_angle(rotation_6d_to_matrix(best[...,:312].reshape(-1,6))).reshape(B,T,1,156)
        data['joints']=smpl.auxiliary_joints(out).reshape(B,T,66,3)
        data['native_joints']=out.joints.reshape(B,T,-1,3)
        data['grasp_valid']=persistent.float()
        data['hand_label_valid']=(persistent|(active<.5)).float()*data['frame_valid'][...,None]
    return data,{'active':int(active.sum()),'grasp_accepted':int(persistent.sum()),'pseudo_not_measured':True}
