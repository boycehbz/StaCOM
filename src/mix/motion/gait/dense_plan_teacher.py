import math

import torch

from mix.motion.gait.pelvis_relative_legs import LEG_ROTATIONS

@torch.no_grad()
def reference(model,gt,sole,plan,target,valid,index,pairs):
    from mix.motion.gait.plan_gt_teacher import interpolate_rotations,interpolate
    from mix.motion.gait import event_book as eb
    original=model.rotations(gt)
    result=original.clone()
    # Root and upper body keep their original clock.
    base=interpolate_rotations(original,index)
    result[:,:,list(LEG_ROTATIONS)]=base[:,:,list(LEG_ROTATIONS)]
    heights=interpolate(sole,index)
    state=plan['state'].detach().argmax(-1)
    truth=eb.rasterize(eb.target_table(target),valid.shape[1],valid)['state'].argmax(-1)
    provenance=torch.zeros_like(valid,dtype=torch.long)
    bank=getattr(model,'gt_gait_template_bank',{}).get('entries',[])
    used=[]
    for b in range(len(valid)):
        n=int(valid[b].sum());lookup=dict(pairs[b])
        quiet=torch.where((truth[b,:n]==0).all(-1))[0]
        idle=torch.where((state[b,:n]==0).all(-1))[0]
        if len(idle):
            if len(quiet):
                selected=quiet[(index[b,idle,None]-quiet[None]).abs().argmin(-1)]
            else:
                selected=sole[b,:n].abs().amax(-1).argmin().expand(len(idle))
            result[b,idle[:,None],torch.tensor(LEG_ROTATIONS,device=gt.device)[None]]=original[b,selected[:,None],torch.tensor(LEG_ROTATIONS,device=gt.device)[None]]
            heights[b,idle]=sole[b,selected]
        for k in range(int(plan['book_table']['count'][b])):
            table=plan['book_table'];s=int(table['side'][b,k])
            a,p,z=[float(table[q][b,k]) for q in ('start','peak','end')]
            t=torch.arange(n,device=gt.device,dtype=gt.dtype)
            selected=torch.where((t>=a)&(t<=z))[0]
            if not len(selected):continue
            local=[j for j in range(int(target['count'][b])) if int((target['first'][b]+j)%2)==s]
            if k in lookup:
                j=lookup[k];kind=1
            elif local:
                j=min(local,key=lambda j:abs(float(target['peak'][b,j])-p));kind=2
            else:
                j=None;kind=3
            if j is not None:
                ga,gp,gz=[float(target[q][b,j]) for q in ('start','peak','end')]
                source_rot=original[b:b+1];source_sole=sole[b:b+1]
                origin=dict(kind='matched' if kind==1 else 'same_sequence_reused',event=j)
            else:
                choices=[e for e in bank if e['side']==s]
                if not choices:
                    raise RuntimeError('Dense GT teacher requires a training-only template bank for missing-side events')
                e=min(choices,key=lambda e:abs(math.log(max(z-a,1)/max(e['end']-e['start'],1)))+
                      abs(e['height']-float(table['height'][b,k]))/.1+
                      (0. if model.v3_plan_authority_settings.get('root_anchored_landing',False) else
                       float((e['landing'].to(gt)-table['landing'][b,k]).norm())/.3))
                ga,gp,gz=e['start'],e['peak'],e['end']
                source_rot=e['rotations'][None].to(gt);source_sole=e['sole'][None].to(gt)
                origin=dict(kind='training_bank',train_index=e['train_index'],event=e['event'],object=e['object'])
            phase_t=t[selected]
            source_t=torch.where(phase_t<=p,
                ga+(phase_t-a)/max(p-a,1e-5)*(gp-ga),
                gp+(phase_t-p)/max(z-p,1e-5)*(gz-gp)).clamp(0,source_rot.shape[1]-1)
            sampled=interpolate_rotations(source_rot,source_t[None])[0]
            result[b,selected[:,None],torch.tensor(LEG_ROTATIONS,device=gt.device)[None]]=sampled[:,list(LEG_ROTATIONS)]
            heights[b,selected]=interpolate(source_sole,source_t[None])[0]
            provenance[b,selected]=kind
            used.append(dict(batch=b,planned_event=k,side=s,**origin))
    return result,heights,dict(provenance=provenance,templates=used)
