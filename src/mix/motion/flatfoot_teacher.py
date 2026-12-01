import numpy as np

import torch

from scipy.ndimage import gaussian_filter1d,maximum_filter1d

from mix.motion.flatfoot_support import FootRepair,flat_delta,foot_frame

from mix.motion.gait.plan_gt_teacher import two_bone,between

from utils.rotation_conversions import axis_angle_to_matrix,matrix_to_axis_angle

VERSION='whole_sequence_flatfoot_v46'

EDITED=(1,2,4,5,7,8,10,11,16,17,18,19,20,21)

def oriented_frame(bone,forward):
    axis=torch.nn.functional.normalize(bone,dim=-1)
    front=forward-(forward*axis).sum(-1,keepdim=True)*axis
    front=torch.nn.functional.normalize(front,dim=-1)
    return torch.stack((axis,front,torch.cross(axis,front,dim=-1)),-1)

class Repair(FootRepair):
    def globals_all(self,r,f):
        g=[]
        for j in range(22):g.append(f[...,:3,:3]@r[...,j,:,:] if j==0 else g[self.parents[j]]@r[...,j,:,:])
        return g

    def flatten(self,r,b,t,f,heading,iterations=6):
        r=r.clone();r[:,:,[10,11]]=torch.eye(3,device=self.device)
        up=torch.zeros_like(heading);up[...,1]=1
        target=torch.stack((torch.cross(up,heading,dim=-1),up,heading),-1)
        template=self.body.model.v_template[self.marker_ids].reshape(2,3,3)
        winding=torch.cross(template[:,0]-template[:,2],template[:,1]-template[:,2],dim=-1)[:,1].sign()
        for _ in range(iterations):
            markers,_,_=self.geometry(r,b,t,f)
            # Fixed anatomical winding distinguishes sole-down from sole-up.
            # Flipping normal according to world Y accepts inverted feet.
            forward=torch.nn.functional.normalize(markers[...,:2,:].mean(-2)-markers[...,2,:],dim=-1)
            normal=torch.nn.functional.normalize(torch.cross(markers[...,0,:]-markers[...,2,:],markers[...,1,:]-markers[...,2,:],dim=-1),dim=-1)*winding[None,None,:,None]
            right=torch.nn.functional.normalize(torch.cross(normal,forward,dim=-1),dim=-1)
            frame=torch.stack((right,torch.cross(forward,right,dim=-1),forward),-1)
            delta=target@frame.transpose(-1,-2);g=self.globals_all(r,f)
            for side in (0,1):r[:,:,7+side]=g[4+side].transpose(-1,-2)@delta[:,:,side]@g[7+side]
        return r

    @torch.no_grad()
    def repair_all(self,pose,beta,trans,frame,ground,chunk=48,compensate_root=True):
        # Solve heading once on the full recording. Recomputing horizontal
        # direction during flatten iterations can flip a near-vertical foot.
        forwards=[];poles=[];arm_planes=[]
        for start in range(0,pose.shape[1],chunk):
            end=min(start+chunk,pose.shape[1])
            def ten(x):return torch.as_tensor(x[:,start:end].copy(),device=self.device,dtype=torch.float32)
            r=axis_angle_to_matrix(ten(pose).reshape(len(pose),end-start,52,3));b,t,f=ten(beta),ten(trans),ten(frame)
            marker,_,native=self.geometry(r,b,t,f)
            world=torch.einsum('btij,btvj->btvi',f[...,:3,:3],native)+f[...,None,:3,3]
            arm=[]
            for side in (0,1):
                h,k,a=[world[:,:,j+side] for j in (16,18,20)]
                axis=torch.nn.functional.normalize(a-h,dim=-1)
                bend=(k-h)-((k-h)*axis).sum(-1,keepdim=True)*axis
                arm.append(torch.cross(axis,bend,dim=-1))
            arm_planes.append(torch.stack(arm,2).cpu().numpy())
            forwards.append((marker[...,:2,:].mean(-2)-marker[...,2,:]).cpu().numpy())
            # Root lateral axis remains well defined during deep forward bends.
            lateral=self.globals_all(r,f)[0][...,:,0]
            poles.append(torch.stack((-lateral[...,2],torch.zeros_like(lateral[...,0]),lateral[...,0]),-1).cpu().numpy())
        forward=np.concatenate(forwards,1)
        yaw=np.unwrap(np.arctan2(forward[...,0],forward[...,2]),axis=1)
        yaw=gaussian_filter1d(yaw,2.,axis=1,mode='nearest')
        for i in range(1,yaw.shape[1]):yaw[:,i]=yaw[:,i-1]+np.clip(yaw[:,i]-yaw[:,i-1],-.12,.12)
        heading=np.stack((np.sin(yaw),np.zeros_like(yaw),np.cos(yaw)),-1)
        pole=gaussian_filter1d(np.concatenate(poles,1),2.,axis=1,mode='nearest')
        pole[...,1]=0
        pole/=np.maximum(np.linalg.norm(pole,axis=-1,keepdims=True),1e-7)
        arm_pole=np.concatenate(arm_planes,1)
        for i in range(1,arm_pole.shape[1]):
            dot=(arm_pole[:,i]*arm_pole[:,i-1]).sum(-1,keepdims=True)
            arm_pole[:,i]*=np.where(dot<0,-1.,1.)
        arm_pole=gaussian_filter1d(arm_pole,3.,axis=1,mode='nearest')
        # Pass one determines vertical root compensation over the entire clip.
        shifts=[]
        for start in range(0,pose.shape[1],chunk):
            end=min(start+chunk,pose.shape[1])
            def ten(x):return torch.as_tensor(x[:,start:end],device=self.device,dtype=torch.float32)
            r=axis_angle_to_matrix(ten(pose).reshape(len(pose),end-start,52,3));b,t,f=ten(beta),ten(trans),ten(frame)
            _,oldsole,_=self.geometry(r,b,t,f);flat=self.flatten(r,b,t,f,ten(heading))
            _,sole,_=self.geometry(flat,b,t,f)
            # Preserve original clearance, except original penetration is lifted.
            floor=torch.as_tensor(ground,device=self.device).reshape(-1,1,1)+.002
            target=oldsole.maximum(floor)
            shifts.append((target-sole).amin(-1).clamp_max(0).cpu().numpy())
        shift=np.concatenate(shifts,1)
        # Smooth negative majorant prevents jitter without sacrificing reach.
        shift=-gaussian_filter1d(maximum_filter1d(-shift,size=9,axis=1,mode='nearest'),2.,axis=1,mode='nearest')
        if not compensate_root:shift[:]=0
        result=pose.copy();translation=trans.copy();arm_error=[]
        for start in range(0,pose.shape[1],chunk):
            end=min(start+chunk,pose.shape[1])
            def ten(x):return torch.as_tensor(x[:,start:end],device=self.device,dtype=torch.float32)
            orig=axis_angle_to_matrix(ten(pose).reshape(len(pose),end-start,52,3));b,t,f=ten(beta),ten(trans),ten(frame)
            markers,oldsole,native=self.geometry(orig,b,t,f)
            world=torch.einsum('btij,btvj->btvi',f[...,:3,:3],native)+f[...,None,:3,3]
            flat=self.flatten(orig,b,t,f,ten(heading));_,flatsole,_=self.geometry(flat,b,t,f)
            sh=torch.as_tensor(shift[:,start:end],device=self.device)
            dy=torch.zeros_like(t);dy[...,1]=sh
            newt=t+torch.einsum('btji,btj->bti',f[...,:3,:3],dy)
            translation[:,start:end]=newt.cpu().numpy()
            target=oldsole.maximum(torch.as_tensor(ground,device=self.device).reshape(-1,1,1)+.002)
            desired=world[:,:,[7,8]].clone();desired[...,1]+=target-flatsole
            rootg=self.globals_all(orig,f);flatg=self.globals_all(flat,f);r=flat.clone()
            for side in (0,1):
                hip,knee,ankle=1+side,4+side,7+side
                h,k,a=[world[:,:,j]+dy for j in (hip,knee,ankle)]
                # A fixed, smoothly moving forward pole avoids the undefined
                # bend plane of almost straight recorded knees.
                goal=desired[:,:,side];u=(k-h).norm(dim=-1,keepdim=True);l=(a-k).norm(dim=-1,keepdim=True)
                delta=goal-h;distance=delta.norm(dim=-1,keepdim=True)
                reach=distance.minimum(u+l-1e-4).maximum((u-l).abs()+1e-4)
                axis=torch.nn.functional.normalize(delta,dim=-1)
                direction=ten(pole);direction=direction-(direction*axis).sum(-1,keepdim=True)*axis
                direction=torch.nn.functional.normalize(direction,dim=-1)
                along=(u.square()+reach.square()-l.square())/(2*reach)
                nk=h+along*axis+(u.square()-along.square()).clamp_min(0).sqrt()*direction
                na=h+reach*axis
                # Align a second anatomical axis too: minimal bone rotation
                # alone leaves arbitrary axial twist near a straight knee.
                front=ten(pole);right=torch.stack((front[...,2],torch.zeros_like(front[...,0]),-front[...,0]),-1)
                gh=oriented_frame(nk-h,right)@oriented_frame(k-h,rootg[hip][...,:,0]).transpose(-1,-2)@rootg[hip]
                gk=oriented_frame(na-nk,right)@oriented_frame(a-k,rootg[knee][...,:,0]).transpose(-1,-2)@rootg[knee]
                r[:,:,hip]=rootg[0].transpose(-1,-2)@gh
                r[:,:,knee]=gh.transpose(-1,-2)@gk
                r[:,:,ankle]=gk.transpose(-1,-2)@flatg[ankle]
            # Body lowered as a whole: compensate arms to keep measured wrist
            # position and orientation, including finger poses, in world space.
            for side in (0,1):
                shoulder,elbow,wrist=16+side,18+side,20+side
                if not compensate_root:
                    r[:,:,[shoulder,elbow,wrist]]=orig[:,:,[shoulder,elbow,wrist]]
                    arm_error.append(np.zeros(1));continue
                h,k,a=[world[:,:,j]+dy for j in (shoulder,elbow,wrist)]
                nk,na,error=two_bone(h,k,a,world[:,:,wrist]);arm_error.append(error.cpu().numpy())
                gh=between(k-h,nk-h)@rootg[shoulder]
                gk=between(a-k,na-nk)@rootg[elbow]
                r[:,:,shoulder]=rootg[self.parents[shoulder]].transpose(-1,-2)@gh
                r[:,:,elbow]=gh.transpose(-1,-2)@gk
                r[:,:,wrist]=gk.transpose(-1,-2)@rootg[wrist]
            # Re-solving surface orientation absorbs skinning changes from IK.
            r=self.flatten(r,b,newt,f,ten(heading),iterations=4)
            aa=matrix_to_axis_angle(r[:,:,list(EDITED)]).cpu().numpy()
            view=result[:,start:end].reshape(len(pose),end-start,52,3)
            for i,j in enumerate(EDITED):view[:,:,j]=aa[:,:,i]
        return result,translation,dict(root_shift_m=shift,arm_unreachable_max_m=float(max(v.max() for v in arm_error)))
